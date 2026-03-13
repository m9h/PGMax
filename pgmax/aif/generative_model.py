"""Generative model for Active Inference on discrete POMDPs.

Implements the generative model as a factor graph using PGMax primitives.
Following Smith et al. (2022), a discrete POMDP generative model consists of:

    A: Likelihood mapping P(o|s) — "What observations do I expect given states?"
    B: Transition model P(s'|s,a) — "How do my actions change the world?"
    C: Preferences ln P(o) — "What observations do I prefer?"
    D: Prior beliefs P(s_0) — "What do I believe before observing anything?"
    E: Policy prior P(π) — "What habits/policies am I predisposed toward?"

The factor graph representation (following Forney/normal factor graph convention):

    D → [s_0] → A → [o_0]
                 ↓
          B(a) → [s_1] → A → [o_1]
                          ↓
                   B(a) → [s_2] → A → [o_2]

Each A, B becomes a factor connecting state and observation/next-state variables.
C enters as evidence on observation variables (preferred observations).
D enters as evidence on the initial state variable.
"""

from typing import Optional, Sequence
import dataclasses

import jax.numpy as jnp
import numpy as np

from pgmax import fgraph, fgroup, infer, vgroup


@dataclasses.dataclass
class GenerativeModel:
    """A discrete POMDP generative model backed by a PGMax factor graph.

    This is the core data structure for Active Inference. It wraps the
    standard A, B, C, D, E matrices and provides methods to build factor
    graphs for belief updating and policy evaluation.

    Following Smith et al. (2022) Section 2:
        "The generative model specifies beliefs about how hidden states
        generate observations (A matrix) and how states transition over
        time as a function of actions (B matrix)."

    Args:
        A: Likelihood matrices. Shape: (num_modalities,) list of arrays,
            each with shape (num_obs_m, num_states_f1, ..., num_states_fN).
            For single-factor models: list of (num_obs, num_states) arrays.
        B: Transition matrices. Shape: (num_factors,) list of arrays,
            each with shape (num_states_f, num_states_f, num_actions_f).
            B[f][:, s, a] = P(s'|s, a) for factor f.
        C: Observation preferences (log-preferences). Shape: (num_modalities,)
            list of arrays, each with shape (num_obs_m,).
        D: Prior beliefs over initial states. Shape: (num_factors,) list of
            arrays, each with shape (num_states_f,).
        E: Policy prior (habits). Shape: (num_policies,) array.
            Default: uniform over policies.
        T: Planning horizon (number of future timesteps to consider).
    """

    A: list[np.ndarray]
    B: list[np.ndarray]
    C: list[np.ndarray]
    D: list[np.ndarray]
    E: Optional[np.ndarray] = None
    T: int = 1

    def __post_init__(self):
        # Validate and normalize inputs
        self.A = [np.asarray(a, dtype=np.float64) for a in self.A]
        self.B = [np.asarray(b, dtype=np.float64) for b in self.B]
        self.C = [np.asarray(c, dtype=np.float64) for c in self.C]
        self.D = [np.asarray(d, dtype=np.float64) for d in self.D]

        self.num_modalities = len(self.A)
        self.num_factors = len(self.B)
        self.num_obs = [a.shape[0] for a in self.A]
        self.num_states = [b.shape[0] for b in self.B]
        self.num_actions = [b.shape[-1] for b in self.B]

        # Enumerate all policies (action sequences of length T)
        # For single-factor: each policy is a sequence of T actions
        if self.num_factors == 1:
            na = self.num_actions[0]
            if self.T == 1:
                self.policies = np.arange(na).reshape(-1, 1, 1)
            else:
                # All T-length action sequences
                import itertools
                seqs = list(itertools.product(range(na), repeat=self.T))
                self.policies = np.array(seqs).reshape(-1, self.T, 1)
        else:
            # Multi-factor: policies are joint action sequences
            import itertools
            action_combos = list(itertools.product(
                *[range(na) for na in self.num_actions]
            ))
            if self.T == 1:
                self.policies = np.array(action_combos).reshape(
                    -1, 1, self.num_factors
                )
            else:
                time_combos = list(itertools.product(
                    action_combos, repeat=self.T
                ))
                self.policies = np.array(time_combos).reshape(
                    -1, self.T, self.num_factors
                )

        self.num_policies = len(self.policies)

        if self.E is None:
            self.E = np.ones(self.num_policies) / self.num_policies
        self.E = np.asarray(self.E, dtype=np.float64)

    def build_belief_graph(self) -> tuple:
        """Build a factor graph for state inference (belief updating).

        Creates variables for hidden states and observations at the current
        timestep, connected by A-matrix likelihood factors.

        Following Smith et al. (2022) Section 3.1:
            "State estimation involves inverting the generative model to
            infer the most likely hidden states given observations."

        Returns:
            Tuple of (factor_graph, state_vars, obs_vars, inferer).
        """
        # Create state variables (one per factor)
        state_vars = [
            vgroup.NDVarArray(num_states=ns, shape=(1,))
            for ns in self.num_states
        ]

        # Create observation variables (one per modality)
        obs_vars = [
            vgroup.NDVarArray(num_states=no, shape=(1,))
            for no in self.num_obs
        ]

        fg = fgraph.FactorGraph(variable_groups=state_vars + obs_vars)

        # Add A-matrix factors (likelihood)
        # For single-factor: A[m] has shape (num_obs_m, num_states)
        for m in range(self.num_modalities):
            a_matrix = self.A[m]
            if a_matrix.ndim == 2:
                # Single-factor: pairwise factor between state[0] and obs[m]
                # log_potential_matrix[s, o] = log P(o|s)
                log_a = np.log(np.clip(a_matrix.T, 1e-16, None))
                fg.add_factors(fgroup.PairwiseFactorGroup(
                    variables_for_factors=[[state_vars[0][0], obs_vars[m][0]]],
                    log_potential_matrix=log_a,
                ))

        return fg, state_vars, obs_vars

    def build_policy_graph(
        self,
        policy: np.ndarray,
        current_beliefs: list[np.ndarray],
    ) -> tuple:
        """Build a factor graph for evaluating a single policy.

        Unrolls the generative model T steps into the future under a
        specific policy (action sequence), connecting states via
        B-matrix transition factors and states to observations via
        A-matrix likelihood factors.

        Following Smith et al. (2022) Section 3.2:
            "Expected free energy scores each policy by the expected
            information gain and expected pragmatic value over the
            future trajectory it implies."

        Args:
            policy: Action sequence of shape (T, num_factors).
            current_beliefs: Current posterior beliefs, list of arrays.

        Returns:
            Tuple of (factor_graph, state_vars_per_t, obs_vars_per_t, inferer).
        """
        T = policy.shape[0]

        # Create variables for each timestep
        state_vars = [
            [vgroup.NDVarArray(num_states=ns, shape=(1,))
             for ns in self.num_states]
            for _ in range(T + 1)  # t=0 (current) through t=T
        ]
        obs_vars = [
            [vgroup.NDVarArray(num_states=no, shape=(1,))
             for no in self.num_obs]
            for _ in range(T + 1)
        ]

        all_var_groups = []
        for t_states in state_vars:
            all_var_groups.extend(t_states)
        for t_obs in obs_vars:
            all_var_groups.extend(t_obs)

        fg = fgraph.FactorGraph(variable_groups=all_var_groups)

        # Add A-matrix factors at each timestep
        for t in range(T + 1):
            for m in range(self.num_modalities):
                a_matrix = self.A[m]
                if a_matrix.ndim == 2:
                    log_a = np.log(np.clip(a_matrix.T, 1e-16, None))
                    fg.add_factors(fgroup.PairwiseFactorGroup(
                        variables_for_factors=[
                            [state_vars[t][0][0], obs_vars[t][m][0]]
                        ],
                        log_potential_matrix=log_a,
                    ))

        # Add B-matrix transition factors (conditioned on policy actions)
        for t in range(T):
            for f in range(self.num_factors):
                action = policy[t, f]
                # B[f][:, :, action] is the transition matrix for this action
                b_action = self.B[f][:, :, action]
                log_b = np.log(np.clip(b_action.T, 1e-16, None))
                # Pairwise factor: state[t][f] → state[t+1][f]
                fg.add_factors(fgroup.PairwiseFactorGroup(
                    variables_for_factors=[
                        [state_vars[t][f][0], state_vars[t + 1][f][0]]
                    ],
                    log_potential_matrix=log_b,
                ))

        return fg, state_vars, obs_vars

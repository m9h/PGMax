"""Belief updating and Expected Free Energy via PGMax belief propagation.

Implements the two core inference operations of Active Inference:

1. **State estimation** (belief updating): Given an observation, update
   beliefs about hidden states by running sum-product BP on the
   generative model's factor graph.

2. **Expected Free Energy** (EFE): For each candidate policy, compute
   the expected information gain (epistemic value) and expected
   pragmatic value (preference satisfaction) over the predicted
   future trajectory.

Following Smith et al. (2022) Sections 3.1 and 3.2:

    "State estimation involves inverting the generative model...
    Expected free energy G(π) decomposes into pragmatic and epistemic
    components: G(π) = -E[ln P(o|C)] - E[H[P(o|s)]]"

The key insight: PGMax's belief propagation gives us approximate
posterior marginals via sum-product BP. These marginals are exactly
what we need to compute both the pragmatic and epistemic terms of EFE.
"""

import jax
import jax.numpy as jnp
import numpy as np

from pgmax import infer

from pgmax.aif.generative_model import GenerativeModel


def infer_states(
    gm: GenerativeModel,
    observation: list[int],
    prior_beliefs: list[np.ndarray] | None = None,
    num_iters: int = 16,
    damping: float = 0.5,
) -> list[np.ndarray]:
    """Update beliefs about hidden states given a new observation.

    Constructs the belief factor graph, clamps observation evidence,
    sets prior beliefs as state evidence, and runs sum-product BP
    to compute posterior marginals over hidden states.

    Following Smith et al. (2022) Section 3.1:
        Q(s) ∝ P(o|s) · P(s)
    Implemented via message passing on the factor graph.

    Args:
        gm: The generative model.
        observation: List of observation indices, one per modality.
        prior_beliefs: Prior beliefs over states (list of arrays).
            Defaults to D (initial priors) if None.
        num_iters: Number of BP iterations.
        damping: Message damping factor (0=no damping, 1=no update).

    Returns:
        Posterior beliefs as list of arrays (one per state factor).
    """
    if prior_beliefs is None:
        prior_beliefs = gm.D

    fg, state_vars, obs_vars = gm.build_belief_graph()

    # Build evidence updates
    evidence = {}

    # Prior beliefs on states (log-space)
    for f in range(gm.num_factors):
        log_prior = np.log(np.clip(prior_beliefs[f], 1e-16, None))
        evidence[state_vars[f]] = log_prior.reshape(1, -1)

    # Clamp observations (strong evidence)
    for m in range(gm.num_modalities):
        obs_evidence = np.full(gm.num_obs[m], -100.0)
        obs_evidence[observation[m]] = 0.0
        evidence[obs_vars[m]] = obs_evidence.reshape(1, -1)

    # Run sum-product BP
    bp = infer.build_inferer(fg.bp_state, backend="bp")
    bp_arrays = bp.init(evidence_updates=evidence)
    bp_arrays = bp.run(bp_arrays, num_iters=num_iters,
                       damping=damping, temperature=1.0)

    # Extract posterior marginals
    beliefs = bp.get_beliefs(bp_arrays)
    marginals = infer.get_marginals(beliefs)

    posterior = []
    for f in range(gm.num_factors):
        post_f = np.array(marginals[state_vars[f]]).flatten()
        posterior.append(post_f)

    return posterior


def expected_free_energy(
    gm: GenerativeModel,
    policy: np.ndarray,
    current_beliefs: list[np.ndarray],
    num_iters: int = 8,
    damping: float = 0.5,
) -> float:
    """Compute Expected Free Energy G(π) for a single policy.

    G(π) decomposes into pragmatic and epistemic terms:

        G(π) = Σ_t [ -pragmatic_t - epistemic_t ]

    Where (following Smith et al., 2022, Eq. 4):
        pragmatic_t  = E_Q(o_t|π) [ln P(o_t)]     (preference satisfaction)
        epistemic_t  = -E_Q(s_t|π) [H[P(o_t|s_t)]] (expected information gain)

    The pragmatic term drives the agent toward preferred observations.
    The epistemic term drives the agent toward states that reduce
    uncertainty about observations (information-seeking).

    PGMax contribution: We use belief propagation on the unrolled
    factor graph to compute Q(s_t|π) and Q(o_t|π) simultaneously,
    rather than computing them analytically from matrix operations.
    This scales to large state spaces where matrix operations are
    infeasible.

    Args:
        gm: The generative model.
        policy: Action sequence, shape (T, num_factors).
        current_beliefs: Current posterior beliefs.
        num_iters: BP iterations for policy evaluation.
        damping: BP damping factor.

    Returns:
        G(π): Expected free energy (lower is better — agent minimizes G).
    """
    T = policy.shape[0]
    fg, state_vars, obs_vars = gm.build_policy_graph(
        policy, current_beliefs
    )

    # Set current beliefs as evidence on t=0 states
    evidence = {}
    for f in range(gm.num_factors):
        log_beliefs = np.log(np.clip(current_beliefs[f], 1e-16, None))
        evidence[state_vars[0][f]] = log_beliefs.reshape(1, -1)

    # Set preferences as evidence on future observation variables
    for t in range(1, T + 1):
        for m in range(gm.num_modalities):
            evidence[obs_vars[t][m]] = gm.C[m].reshape(1, -1)

    # Run sum-product BP
    bp = infer.build_inferer(fg.bp_state, backend="bp")
    bp_arrays = bp.init(evidence_updates=evidence)
    bp_arrays = bp.run(bp_arrays, num_iters=num_iters,
                       damping=damping, temperature=1.0)

    beliefs = bp.get_beliefs(bp_arrays)
    marginals = infer.get_marginals(beliefs)

    G = 0.0

    for t in range(1, T + 1):
        # Pragmatic value: E_Q(o_t|π) [ln P(o_t)]
        # = Σ_o Q(o_t|π) · C(o_t)
        for m in range(gm.num_modalities):
            q_o = np.array(marginals[obs_vars[t][m]]).flatten()
            pragmatic = np.sum(q_o * gm.C[m])
            G -= pragmatic  # Negative because we minimize G

        # Epistemic value: -E_Q(s_t|π) [H[P(o_t|s_t)]]
        # = Σ_s Q(s_t|π) · Σ_o A(o|s) · ln A(o|s)
        for f in range(gm.num_factors):
            q_s = np.array(marginals[state_vars[t][f]]).flatten()
            for m in range(gm.num_modalities):
                a_matrix = gm.A[m]
                if a_matrix.ndim == 2:
                    # H[P(o|s)] for each state s
                    log_a = np.log(np.clip(a_matrix, 1e-16, None))
                    entropy_per_state = -np.sum(
                        a_matrix * log_a, axis=0
                    )
                    epistemic = np.sum(q_s * entropy_per_state)
                    G -= epistemic  # Subtract because high entropy = high info gain

    return float(G)

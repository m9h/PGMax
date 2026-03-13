"""High-level Active Inference agent using PGMax factor graph inference.

Provides a simple, batteries-included agent that wraps the generative
model, belief updating, policy selection, and learning into a single
step() interface.

The agent loop follows Smith et al. (2022) Figure 1:

    1. Observe → 2. Infer states → 3. Evaluate policies →
    4. Select action → 5. Act → 6. Learn → repeat

Example usage:
    >>> from pgmax.aif import agent, generative_model
    >>> import numpy as np
    >>>
    >>> # Define a simple 2-state, 2-observation, 2-action POMDP
    >>> A = [np.array([[0.9, 0.1],    # P(o=0|s)
    ...                [0.1, 0.9]])]  # P(o=1|s)
    >>> B = [np.array([[[0.9, 0.1],   # P(s'|s, a=0)
    ...                 [0.1, 0.9]],
    ...                [[0.1, 0.9],   # P(s'|s, a=1)
    ...                 [0.9, 0.1]]])]
    >>> C = [np.array([1.0, -1.0])]   # Prefer observation 0
    >>> D = [np.array([0.5, 0.5])]    # Uncertain initial beliefs
    >>>
    >>> gm = generative_model.GenerativeModel(A=A, B=B, C=C, D=D)
    >>> aia = agent.ActiveInferenceAgent(gm, gamma=4.0)
    >>>
    >>> # Agent-environment loop
    >>> obs = [0]  # Initial observation
    >>> for t in range(10):
    ...     action, info = aia.step(obs)
    ...     obs = environment.step(action)  # Your environment
    ...     aia.learn(reward)               # Optional habit learning

References:
    Smith, Friston & Whyte (2022). A Step-by-Step Tutorial on Active
        Inference. Journal of Mathematical Psychology.
    Da Costa et al. (2020). Active Inference on Discrete State-Spaces.
"""

from typing import Any, Optional

import numpy as np

from pgmax.aif.generative_model import GenerativeModel
from pgmax.aif import inference as aif_inference
from pgmax.aif import policy as aif_policy


class ActiveInferenceAgent:
    """An Active Inference agent using PGMax for factor graph inference.

    Maintains beliefs about hidden states and selects actions by
    minimizing expected free energy over candidate policies.

    Args:
        gm: The generative model (POMDP).
        gamma: Policy precision (inverse temperature). Higher values
            make the agent more exploitative. Default 4.0.
        learning_rate: Rate of habit learning. Default 0.1.
        bp_iters: Number of BP iterations for inference. Default 16.
        seed: Random seed for reproducibility.
    """

    def __init__(
        self,
        gm: GenerativeModel,
        gamma: float = 4.0,
        learning_rate: float = 0.1,
        bp_iters: int = 16,
        seed: int = 42,
    ):
        self.gm = gm
        self.gamma = gamma
        self.learning_rate = learning_rate
        self.bp_iters = bp_iters
        self.rng = np.random.RandomState(seed)

        # Initialize beliefs from priors
        self.beliefs = [d.copy() for d in gm.D]

        # Policy prior (habits)
        self.E = gm.E.copy()

        # History for analysis
        self.belief_history: list[list[np.ndarray]] = []
        self.action_history: list[int] = []
        self.efe_history: list[np.ndarray] = []
        self.policy_prob_history: list[np.ndarray] = []

    def step(
        self,
        observation: list[int],
    ) -> tuple[int, dict[str, Any]]:
        """Perform one step of the Active Inference loop.

        1. Update beliefs given observation (state inference)
        2. Evaluate expected free energy for all policies
        3. Select action from posterior over policies

        Args:
            observation: List of observation indices, one per modality.

        Returns:
            Tuple of (action_index, info_dict) where info_dict contains:
                - beliefs: Updated posterior beliefs
                - G: EFE values for each policy
                - policy_probs: Posterior over policies
                - selected_policy: Index of selected policy
        """
        # 1. Belief updating (state inference via BP)
        self.beliefs = aif_inference.infer_states(
            self.gm, observation,
            prior_beliefs=self.beliefs,
            num_iters=self.bp_iters,
        )
        self.belief_history.append([b.copy() for b in self.beliefs])

        # 2. Policy evaluation (EFE via BP on unrolled graph)
        G = aif_policy.evaluate_policies(
            self.gm, self.beliefs,
            num_iters=self.bp_iters // 2,
        )
        self.efe_history.append(G.copy())

        # 3. Action selection
        policy_idx, policy_probs = aif_policy.select_action(
            G, self.E, self.gamma, rng=self.rng,
        )
        self.policy_prob_history.append(policy_probs.copy())

        # Extract the first action from the selected policy
        selected_policy = self.gm.policies[policy_idx]
        action = int(selected_policy[0, 0])  # First timestep, first factor
        self.action_history.append(action)

        info = {
            "beliefs": [b.copy() for b in self.beliefs],
            "G": G,
            "policy_probs": policy_probs,
            "selected_policy": policy_idx,
        }
        return action, info

    def learn(self, outcome_valence: float) -> None:
        """Update habits and precision based on outcome.

        Args:
            outcome_valence: How good the outcome was.
                Positive = reinforce last action, negative = suppress.
        """
        if self.action_history:
            # Find which policy was last selected
            last_policy_idx = (
                self.policy_prob_history[-1].argmax()
                if self.policy_prob_history
                else 0
            )
            self.E = aif_policy.update_habits(
                self.E, last_policy_idx, outcome_valence,
                learning_rate=self.learning_rate,
            )

    def update_precision(self, prediction_error: float) -> None:
        """Adapt policy precision based on prediction error.

        Args:
            prediction_error: Magnitude of surprise.
        """
        self.gamma = aif_policy.update_precision(
            self.gamma, prediction_error,
        )

    def reset(self) -> None:
        """Reset beliefs to priors (keep learned habits)."""
        self.beliefs = [d.copy() for d in self.gm.D]
        self.belief_history.clear()
        self.action_history.clear()
        self.efe_history.clear()
        self.policy_prob_history.clear()

    def get_state_summary(self) -> dict[str, Any]:
        """Return a summary of the agent's internal state."""
        return {
            "beliefs": {
                f"factor_{f}": self.beliefs[f].tolist()
                for f in range(self.gm.num_factors)
            },
            "gamma": self.gamma,
            "E": self.E.tolist(),
            "num_actions_taken": len(self.action_history),
        }

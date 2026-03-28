"""Policy evaluation and action selection for Active Inference.

Implements the policy selection mechanism described in Smith et al. (2022):

    P(π) = σ( -γ·G(π) + ln E(π) )

Where:
    G(π) = Expected Free Energy of policy π
    E(π) = Prior probability of policy π (habits)
    γ    = Precision (inverse temperature) over policies
    σ    = Softmax function

The agent selects policies that minimize expected free energy while
respecting habitual preferences. The precision γ controls the
exploration-exploitation tradeoff:
    - Low γ:  Exploratory (all policies roughly equally likely)
    - High γ: Exploitative (strongly favors lowest-G policy)

Following Smith et al. (2022) Section 3.3:
    "Action selection proceeds by evaluating the expected free energy
    of each policy, combining with the policy prior, and selecting
    the most probable policy under the resulting posterior."
"""

from typing import Optional

import numpy as np

from pgmax.aif.generative_model import GenerativeModel
from pgmax.aif import inference


def _softmax(x: np.ndarray) -> np.ndarray:
    """Numerically stable softmax."""
    e_x = np.exp(x - np.max(x))
    return e_x / e_x.sum()


def evaluate_policies(
    gm: GenerativeModel,
    current_beliefs: list[np.ndarray],
    num_iters: int = 8,
    damping: float = 0.5,
) -> np.ndarray:
    """Compute Expected Free Energy for all policies.

    Evaluates G(π) for each policy in the generative model's policy
    space by building and running BP on the unrolled factor graph
    for each candidate action sequence.

    Args:
        gm: The generative model with enumerated policies.
        current_beliefs: Current posterior beliefs over hidden states.
        num_iters: BP iterations per policy evaluation.
        damping: BP damping factor.

    Returns:
        Array of shape (num_policies,) with G(π) values.
    """
    G = np.zeros(gm.num_policies)
    for i, policy in enumerate(gm.policies):
        G[i] = inference.expected_free_energy(
            gm, policy, current_beliefs,
            num_iters=num_iters, damping=damping,
        )
    return G


def select_action(
    G: np.ndarray,
    E: np.ndarray,
    gamma: float = 1.0,
    rng: Optional[np.random.RandomState] = None,
) -> tuple[int, np.ndarray]:
    """Select an action by sampling from the posterior over policies.

    Implements the Active Inference action selection rule:
        P(π) = σ( -γ·G(π) + ln E(π) )

    Following Smith et al. (2022) Eq. 8:
        "The posterior probability of each policy is a softmax function
        of the negative expected free energy, weighted by precision γ
        and augmented by the log policy prior."

    Args:
        G: Expected free energy for each policy, shape (num_policies,).
        E: Policy prior (habits), shape (num_policies,).
        gamma: Policy precision (inverse temperature). Higher = more
            exploitative. Default 1.0.
        rng: Random state for reproducible sampling. If None, uses
            numpy's global RNG.

    Returns:
        Tuple of (selected_policy_index, policy_probabilities).
    """
    log_E = np.log(np.clip(E, 1e-16, None))
    log_posterior = -gamma * G + log_E
    policy_probs = _softmax(log_posterior)

    if rng is not None:
        selected = rng.choice(len(policy_probs), p=policy_probs)
    else:
        selected = np.random.choice(len(policy_probs), p=policy_probs)

    return int(selected), policy_probs


def update_habits(
    E: np.ndarray,
    selected_policy: int,
    outcome_valence: float,
    learning_rate: float = 0.1,
) -> np.ndarray:
    """Update the policy prior (habits) based on outcome.

    Implements Dirichlet-like habit learning:
        E(π) ← E(π) + η · valence   (for the selected policy)

    Following Smith et al. (2022) Section 4.2:
        "Habits accumulate over repeated interactions, biasing future
        policy selection toward previously successful action sequences."

    Args:
        E: Current policy prior, shape (num_policies,).
        selected_policy: Index of the policy that was executed.
        outcome_valence: Scalar indicating how good the outcome was.
            Positive = reinforce, negative = suppress.
        learning_rate: How quickly habits form. Default 0.1.

    Returns:
        Updated E vector (normalized to sum to 1).
    """
    E = E.copy()
    E[selected_policy] += learning_rate * outcome_valence
    E = np.clip(E, 1e-8, None)
    E = E / E.sum()
    return E


def update_precision(
    gamma: float,
    prediction_error: float,
    learning_rate: float = 0.3,
    min_gamma: float = 0.1,
    max_gamma: float = 10.0,
) -> float:
    """Adapt policy precision based on prediction error.

    Precision decreases when the world is surprising (high PE) and
    increases when predictions are accurate (low PE).

    Following Smith et al. (2022) Section 4.3:
        "Precision represents confidence in policy selection. When
        the agent's predictions are accurate, precision increases,
        leading to more decisive action selection."

    Args:
        gamma: Current precision.
        prediction_error: Magnitude of recent prediction error.
        learning_rate: Update rate. Default 0.3.
        min_gamma: Minimum precision. Default 0.1.
        max_gamma: Maximum precision. Default 10.0.

    Returns:
        Updated gamma value.
    """
    target = 1.0 / (1.0 + prediction_error)
    gamma = (1.0 - learning_rate) * gamma + learning_rate * target
    return float(np.clip(gamma, min_gamma, max_gamma))

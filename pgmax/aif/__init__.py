"""Active Inference extension for PGMax.

Implements Active Inference for discrete POMDPs using PGMax's factor graph
infrastructure and belief propagation. Following the pedagogical structure
of Smith, Friston & Whyte (2022) "A Step-by-Step Tutorial on Active Inference."

Modules:
    generative_model: Build POMDP factor graphs from A, B, C, D, E matrices.
    inference: Belief updating and Expected Free Energy computation via BP.
    policy: Policy evaluation and action selection.
    agent: High-level ActiveInferenceAgent wrapping the full loop.

Example:
    >>> from pgmax.aif import generative_model, agent
    >>> gm = generative_model.GenerativeModel(
    ...     A=likelihood_matrix,
    ...     B=transition_matrices,
    ...     C=preference_vector,
    ...     D=prior_beliefs,
    ... )
    >>> aia = agent.ActiveInferenceAgent(gm)
    >>> action = aia.step(observation)

References:
    Smith, Friston & Whyte (2022). A Step-by-Step Tutorial on Active Inference
        and its Application to Empirical Data. Journal of Mathematical Psychology.
    Parr, Pezzulo & Friston (2022). Active Inference: The Free Energy Principle
        in Mind, Brain, and Behavior. MIT Press.
    Da Costa et al. (2020). Active Inference on Discrete State-Spaces:
        A Synthesis. Journal of Mathematical Psychology.
"""

from pgmax.aif.generative_model import GenerativeModel
from pgmax.aif.inference import infer_states
from pgmax.aif.inference import expected_free_energy
from pgmax.aif.policy import evaluate_policies
from pgmax.aif.policy import select_action
from pgmax.aif.agent import ActiveInferenceAgent

__all__ = [
    "GenerativeModel",
    "infer_states",
    "expected_free_energy",
    "evaluate_policies",
    "select_action",
    "ActiveInferenceAgent",
]

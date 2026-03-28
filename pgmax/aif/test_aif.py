"""Tests for the Active Inference extension.

Implements the T-maze example from Smith et al. (2022) Section 5:
A classic Active Inference benchmark where an agent must choose between
two arms of a maze. One arm contains a reward, the other a punishment.
A cue at the center tells the agent which arm is rewarded.
"""

import numpy as np
from pgmax.aif import generative_model, inference, policy, agent


def build_simple_model():
    """Build a minimal 2-state, 2-obs, 2-action model for testing."""
    # A: Likelihood - observations mostly match states
    A = [np.array([
        [0.9, 0.1],  # P(o=0 | s=0)=0.9, P(o=0 | s=1)=0.1
        [0.1, 0.9],  # P(o=1 | s=0)=0.1, P(o=1 | s=1)=0.9
    ])]

    # B: Transitions - two actions
    B = [np.array([
        # a=0: stay (identity-ish)
        [[0.9, 0.1],   # P(s'=0 | s=0, a=0)=0.9, P(s'=0 | s=1, a=0)=0.1
         [0.1, 0.9]],  # P(s'=1 | s=0, a=0)=0.1, P(s'=1 | s=1, a=0)=0.9
        # a=1: switch
        [[0.1, 0.9],
         [0.9, 0.1]],
    ]).transpose(1, 2, 0)]  # Reshape to (num_states, num_states, num_actions)

    # C: Prefer observation 0
    C = [np.array([2.0, -2.0])]

    # D: Uncertain initial beliefs
    D = [np.array([0.5, 0.5])]

    return generative_model.GenerativeModel(A=A, B=B, C=C, D=D, T=1)


def test_generative_model_construction():
    """Test that the generative model initializes correctly."""
    gm = build_simple_model()
    assert gm.num_modalities == 1
    assert gm.num_factors == 1
    assert gm.num_obs == [2]
    assert gm.num_states == [2]
    assert gm.num_actions == [2]
    assert gm.num_policies == 2  # 2 actions, T=1
    print("PASS: generative_model_construction")


def test_belief_graph():
    """Test that the belief factor graph builds correctly."""
    gm = build_simple_model()
    fg, state_vars, obs_vars = gm.build_belief_graph()
    assert len(state_vars) == 1
    assert len(obs_vars) == 1
    print("PASS: belief_graph")


def test_state_inference():
    """Test belief updating via BP."""
    gm = build_simple_model()

    # Observe o=0 → should believe s=0
    posterior = inference.infer_states(gm, observation=[0])
    assert posterior[0][0] > 0.7, f"Expected P(s=0) > 0.7, got {posterior[0][0]:.3f}"
    print(f"  After observing o=0: P(s=0)={posterior[0][0]:.3f}, P(s=1)={posterior[0][1]:.3f}")

    # Observe o=1 → should believe s=1
    posterior = inference.infer_states(gm, observation=[1])
    assert posterior[0][1] > 0.7, f"Expected P(s=1) > 0.7, got {posterior[0][1]:.3f}"
    print(f"  After observing o=1: P(s=0)={posterior[0][0]:.3f}, P(s=1)={posterior[0][1]:.3f}")
    print("PASS: state_inference")


def test_efe_computation():
    """Test Expected Free Energy computation."""
    gm = build_simple_model()

    # If we believe we're in s=0 (which generates preferred o=0),
    # "stay" action should have lower (better) EFE than "switch"
    beliefs_s0 = [np.array([0.9, 0.1])]

    G = policy.evaluate_policies(gm, beliefs_s0)
    print(f"  Beliefs=[0.9, 0.1]: G(stay)={G[0]:.3f}, G(switch)={G[1]:.3f}")
    assert G[0] < G[1], f"Expected G(stay) < G(switch), got {G[0]:.3f} vs {G[1]:.3f}"

    # If we believe we're in s=1 (which generates non-preferred o=1),
    # "switch" action should have lower EFE
    beliefs_s1 = [np.array([0.1, 0.9])]
    G = policy.evaluate_policies(gm, beliefs_s1)
    print(f"  Beliefs=[0.1, 0.9]: G(stay)={G[0]:.3f}, G(switch)={G[1]:.3f}")
    assert G[1] < G[0], f"Expected G(switch) < G(stay), got {G[1]:.3f} vs {G[0]:.3f}"
    print("PASS: efe_computation")


def test_action_selection():
    """Test that the agent selects appropriate actions."""
    gm = build_simple_model()
    G = np.array([-1.0, 0.5])  # Policy 0 is better
    E = np.array([0.5, 0.5])   # Uniform habits

    # With high precision, should strongly prefer policy 0
    _, probs = policy.select_action(G, E, gamma=8.0)
    assert probs[0] > 0.9, f"Expected P(π=0) > 0.9, got {probs[0]:.3f}"
    print(f"  High precision (γ=8): P(stay)={probs[0]:.3f}, P(switch)={probs[1]:.3f}")

    # With low precision, should be more uniform
    _, probs = policy.select_action(G, E, gamma=0.1)
    assert probs[0] < 0.7, f"Expected P(π=0) < 0.7 with low γ, got {probs[0]:.3f}"
    print(f"  Low precision  (γ=0.1): P(stay)={probs[0]:.3f}, P(switch)={probs[1]:.3f}")
    print("PASS: action_selection")


def test_habit_learning():
    """Test that habits update correctly."""
    E = np.array([0.5, 0.5])

    # Positive outcome → reinforce selected policy
    E_new = policy.update_habits(E, selected_policy=0, outcome_valence=1.0)
    assert E_new[0] > E_new[1], f"Expected E[0] > E[1] after reinforcement"
    print(f"  After positive reinforcement of π=0: E={E_new}")

    # Negative outcome → suppress selected policy
    E_new = policy.update_habits(E, selected_policy=0, outcome_valence=-0.5)
    assert E_new[0] < E_new[1], f"Expected E[0] < E[1] after suppression"
    print(f"  After negative reinforcement of π=0: E={E_new}")
    print("PASS: habit_learning")


def test_full_agent_loop():
    """Test the complete agent loop over multiple timesteps."""
    gm = build_simple_model()
    aia = agent.ActiveInferenceAgent(gm, gamma=4.0, seed=42)

    # Simulate: true state is 0, agent should learn to stay
    true_state = 0
    for t in range(5):
        # Generate observation from true state
        obs_probs = gm.A[0][:, true_state]
        obs = int(np.random.choice(len(obs_probs), p=obs_probs))

        action, info = aia.step([obs])

        # Simple environment: action 0 = stay, action 1 = switch
        if action == 1:
            true_state = 1 - true_state

        reward = 1.0 if true_state == 0 else -1.0
        aia.learn(reward)

        print(f"  t={t}: obs={obs}, action={action}, "
              f"state={true_state}, beliefs={info['beliefs'][0].round(2)}")

    # Agent should have learned to prefer staying
    assert aia.E[0] > aia.E[1], "Agent should have learned to prefer 'stay'"
    print(f"  Final habits: E={aia.E.round(3)}")
    print("PASS: full_agent_loop")


if __name__ == "__main__":
    np.random.seed(42)

    test_generative_model_construction()
    print()
    test_belief_graph()
    print()
    test_state_inference()
    print()
    test_efe_computation()
    print()
    test_action_selection()
    print()
    test_habit_learning()
    print()
    test_full_agent_loop()
    print()
    print("=" * 40)
    print("ALL TESTS PASSED")

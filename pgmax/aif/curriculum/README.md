# Spinning Up in Active Inference

**A comprehensive educational curriculum bridging Reinforcement Learning and Active Inference**

Modeled on OpenAI's [Spinning Up in RL](https://spinningup.openai.com/) and [Neuromatch Academy](https://neuromatch.io/), this curriculum takes students from animal behavior foundations through classical RL into Active Inference and the Free Energy Principle.

## Prerequisites

- Python 3.10+
- Comfort with NumPy and basic linear algebra
- Familiarity with probability (Bayes' rule, conditional distributions)
- No prior RL or AIF experience required

### Installation

```bash
# Core dependencies
pip install numpy matplotlib seaborn jupyter

# PGMax Active Inference extension
pip install jax jaxlib
cd /path/to/PGMax && pip install -e .

# neuro-nav (RL environments and agents)
cd /path/to/neuro-nav && pip install -e .

# Optional: Concordia (for capstone modules)
cd /path/to/concordia && pip install -e .
```

## Curriculum Map

### Part 1: Foundations — From Animals to Algorithms (Modules 1–3)

| Module | Title | Key Concept | Hands-On |
|--------|-------|-------------|----------|
| 01 | The Behaving Animal | S-R vs cognitive maps | neuro-nav grid exploration |
| 02 | Bellman and Value | MDPs, value iteration | Tabular VI on FourRooms |
| 03 | TD Learning | Dopamine, prediction errors | TDQ/TDSR on T-maze |

### Part 2: The RL Track — Scaling Up (Modules 4–7)

| Module | Title | Key Concept | Hands-On |
|--------|-------|-------------|----------|
| 04 | Exploration & Exploitation | On/off-policy, UCB | SARSA vs Q-learning |
| 05 | Model-Based RL | Dyna, planning | DynaQ, MBV agents |
| 06 | Policy Gradients | REINFORCE, A2C | TDAC on grid envs |
| 07 | Deep RL | DQN, PPO, SAC | Deep agents, representations |

### Part 3: The Active Inference Track (Modules 8–12)

| Module | Title | Key Concept | Hands-On |
|--------|-------|-------------|----------|
| 08 | Generative Models & FEP | Variational inference | VFE computation |
| 09 | First AIF Agent | A/B/C/D matrices, BP | T-maze from scratch |
| 10 | EFE Decomposition | Pragmatic vs epistemic | Sequential EFE |
| 11 | Learning Generative Models | Differentiable HMM | Parameter recovery |
| 12 | Deep Active Inference | Neural generative models | Encoder/decoder |

### Part 4: Convergence — RL Meets AIF (Modules 13–14)

| Module | Title | Key Concept | Hands-On |
|--------|-------|-------------|----------|
| 13 | The Rosetta Stone | Formal correspondences | Side-by-side comparison |
| 14 | JAX Scaling | Batch agents, vmap | 1→1000 agent benchmark |

### Part 5: Capstone — Social Intelligence (Modules 15–16)

| Module | Title | Key Concept | Hands-On |
|--------|-------|-------------|----------|
| 15 | Hierarchical AIF | Temporal abstraction | Multi-level models |
| 16 | Multi-Agent Commons | Ostrom, social AIF | SustainHub experiment ladder |

## Pedagogical Design

Each module follows a consistent structure:

1. **Narrative opener** — Historical and conceptual context
2. **Mathematical foundations** — Key equations with intuition
3. **Hands-on code** — Working examples from the codebase
4. **Dual Perspective boxes** — RL↔AIF correspondences in every module
5. **Exercises** — 2–3 graded (guided → open-ended)
6. **Further reading** — 3–5 annotated references

## Key References

- Sutton & Barto (2018). *Reinforcement Learning: An Introduction*
- Parr, Pezzulo & Friston (2022). *Active Inference: The Free Energy Principle in Mind, Brain, and Behavior*
- Smith, Friston & Whyte (2022). A step-by-step tutorial on active inference
- Millidge, Tschantz & Buckley (2020). Whence the expected free energy?
- Sajid et al. (2021). Active inference: Demystified and compared

## Codebase Dependencies

This curriculum builds on three interconnected codebases:

- **PGMax-AIF** — Active Inference via factor graph belief propagation (JAX)
- **neuro-nav** — RL agents and neuroscience-inspired environments
- **Concordia/SustainHub** — Multi-agent LLM social simulation with FEP

## License

Apache 2.0 (same as PGMax)

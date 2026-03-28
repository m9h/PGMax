# PGMax Active Inference Extension

## Motivation: Factor Graphs Are the Native Language of Active Inference

Active Inference (Friston, 2010; Parr, Pezzulo & Friston, 2022) formulates
perception, learning, and action as inference on a generative model. The
generative model is naturally expressed as a **Forney-style factor graph**
(Forney, 2001) — the same mathematical structure that PGMax is built to handle.

This extension adds Active Inference primitives to PGMax, enabling
GPU-accelerated, differentiable Active Inference for discrete POMDPs using
PGMax's belief propagation infrastructure.

### Why PGMax, not pymdp or RxInfer?

| Consideration | PGMax | pymdp | RxInfer.jl |
|---|---|---|---|
| Factor graph native | Yes (core design) | No (matrix ops) | Yes |
| GPU/TPU acceleration | Yes (JAX/XLA) | Partial (JAX alpha) | Limited |
| Differentiable inference | Yes (`jax.grad` through BP) | No | Limited |
| Batch agents (`vmap`) | Yes | No | No |
| Ecosystem | Python/JAX (massive) | Python (standalone) | Julia (smaller) |
| Maintained by | Google DeepMind | infer-actively | BIASlab |

PGMax solves the hard infrastructure problem (efficient factor graph inference).
Active Inference is a thin application layer on top.

## Architecture

```
pgmax/aif/
├── __init__.py           # Public API
├── generative_model.py   # POMDP → factor graph builder
├── inference.py          # Belief updating + EFE via BP
├── policy.py             # Policy evaluation + action selection
├── agent.py              # High-level agent interface
└── test_aif.py           # Tests (T-maze benchmark)
```

### Data Flow

Following the pedagogical structure of **Smith, Friston & Whyte (2022)
"A Step-by-Step Tutorial on Active Inference"**:

```
┌─────────────────────────────────────────────────────┐
│                  GENERATIVE MODEL                    │
│                                                      │
│   D → [s₀] ──A──→ [o₀]                             │
│         │                                            │
│       B(a₀)                                          │
│         ↓                                            │
│        [s₁] ──A──→ [o₁] ← C (preferences)          │
│                                                      │
│   Each arrow is a PGMax Factor.                      │
│   Each box is a PGMax Variable.                      │
│   Inference = Belief Propagation on this graph.      │
└─────────────────────────────────────────────────────┘
```

**Step 1: Define the generative model** (Smith et al. §2)

```python
from pgmax.aif import GenerativeModel

gm = GenerativeModel(
    A=[likelihood_matrix],    # P(o|s): what I expect to see
    B=[transition_matrix],    # P(s'|s,a): how actions change the world
    C=[preference_vector],    # ln P(o): what observations I prefer
    D=[prior_beliefs],        # P(s₀): what I believe initially
    T=1,                      # planning horizon
)
```

**Step 2: Belief updating** (Smith et al. §3.1)

Given observation o, infer hidden state s by running sum-product BP:

```python
from pgmax.aif import infer_states

posterior = infer_states(gm, observation=[obs_idx])
# posterior[0] is the posterior distribution over states
```

Under the hood, this:
1. Builds a factor graph with A-matrix likelihood factors
2. Clamps the observation as evidence
3. Sets prior beliefs as state evidence
4. Runs PGMax sum-product BP (temperature=1.0)
5. Extracts posterior marginals

**Step 3: Policy evaluation** (Smith et al. §3.2)

For each candidate policy π (action sequence), compute Expected Free Energy:

```
G(π) = Σ_t [ -E_Q(o_t|π)[ln P(o_t)]  -  E_Q(s_t|π)[H[P(o_t|s_t)]] ]
         └── pragmatic value ──┘     └── epistemic value ──┘
```

Under the hood, this:
1. Unrolls the factor graph T steps into the future
2. Conditions B-matrix factors on the policy's actions
3. Runs BP on the unrolled graph
4. Computes pragmatic + epistemic terms from marginals

**Step 4: Action selection** (Smith et al. §3.3)

```python
P(π) = softmax( -γ · G(π) + ln E(π) )
```

Where γ is precision (confidence) and E is the habit prior.

**Step 5: Learning** (Smith et al. §4)

After acting, update habits (E-vector) and precision (γ) based on outcomes.

## What PGMax Provides That We Need

| Active Inference operation | PGMax primitive used |
|---|---|
| Represent P(o\|s) | `PairwiseFactorGroup` with log A-matrix |
| Represent P(s'\|s,a) | `PairwiseFactorGroup` with log B-matrix |
| Belief updating Q(s) | `infer.build_inferer` + `bp.run` (sum-product) |
| Posterior marginals | `infer.get_marginals` |
| Predicted observations | Marginals on observation variables |
| Counterfactual inference | Build per-policy graph, run BP |
| Differentiable learning | `jax.grad` through BP → learn A,B matrices |
| Batch agent simulation | `jax.vmap` over agent evidence arrays |

## Benchmarks

All tests pass on a simple 2-state, 2-observation, 2-action POMDP:

```
✓ Generative model construction
✓ Factor graph building (belief + policy graphs)
✓ State inference: P(s=0|o=0) = 0.900, P(s=1|o=1) = 0.900
✓ EFE: G(stay) < G(switch) when in preferred state
✓ Action selection: precision controls exploration-exploitation
✓ Habit learning: reinforcement biases future policy selection
✓ Full agent loop: 5-step simulation with belief updating + learning
```

## Roadmap

### Phase 1: Core (complete)
- [x] Generative model → factor graph builder
- [x] Belief updating via sum-product BP
- [x] EFE computation from BP marginals
- [x] Policy selection with precision and habits
- [x] Agent wrapper with step/learn interface
- [x] Basic tests

### Phase 2: Performance
- [ ] `jax.vmap` over batches of agents (shared graph, different evidence)
- [ ] `jax.jit` the full step() loop
- [ ] Benchmark against pymdp on standard tasks (T-maze, epistemic foraging)
- [ ] Multi-factor state spaces (>1 hidden state dimension)

### Phase 3: Learning
- [ ] `jax.grad` through BP to learn A/B matrices from data
- [ ] Structure learning (model comparison via free energy)
- [ ] Integration with Concordia (LLM agents + AIF cognitive layer)

### Phase 4: Scale
- [ ] Hierarchical generative models (deep Active Inference)
- [ ] Continuous-discrete hybrid models (PGMax discrete + JAX continuous)
- [ ] Multi-agent Active Inference (shared factor graphs)

## Contributing

This extension is part of the [SustainHub](https://github.com/m9h/concordia)
project exploring Active Inference for open-source sustainability. We welcome
contributions in:

1. **Benchmarks**: Standard Active Inference tasks (T-maze, epistemic
   foraging, multi-armed bandits) implemented on PGMax
2. **Performance**: JAX compilation, batching, profiling
3. **Integration**: Connecting PGMax-AIF agents to Concordia simulations
4. **Theory**: Multi-factor models, deep temporal models, precision dynamics

### Getting Started

```bash
# Clone the fork
git clone https://github.com/m9h/PGMax.git
cd PGMax
pip install -e .

# Run tests
python pgmax/aif/test_aif.py
```

### Key References

1. **Smith, Friston & Whyte (2022)**. A Step-by-Step Tutorial on Active
   Inference and its Application to Empirical Data. *Journal of Mathematical
   Psychology*, 107.
   — The primary pedagogical reference. Our code follows this paper's structure.

2. **Da Costa et al. (2020)**. Active Inference on Discrete State-Spaces:
   A Synthesis. *Journal of Mathematical Psychology*, 99.
   — Comprehensive treatment of discrete Active Inference.

3. **Parr, Pezzulo & Friston (2022)**. Active Inference: The Free Energy
   Principle in Mind, Brain, and Behavior. MIT Press.
   — Textbook-level treatment.

4. **Forney (2001)**. Codes on Graphs: Normal Realizations. *IEEE Trans.
   Information Theory*, 47(2).
   — The factor graph formalism that PGMax implements.

5. **Zhou et al. (2022)**. PGMax: Factor Graphs for Discrete Probabilistic
   Graphical Models and Loopy Belief Propagation with JAX. *JMLR*, 25.
   — The PGMax paper.

6. **Prakki (2024)**. Active Inference for Self-Organizing Multi-LLM Systems.
   arXiv:2412.10425.
   — Closest existing work combining AIF with LLM agents.

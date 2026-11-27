# Learning Poker: RL Self-Play Agents vs. Equilibrium

Final project for **CSCE 642: Deep Reinforcement Learning**, Texas A&M University, Fall 2026.

**Team:** Keyanu Maloney and Helmut Ulrich

## Research question

How close do standard RL agents trained by self-play get to a Nash equilibrium in poker, and how does that change as the game grows from Kuhn Poker (12 information sets) to Leduc Hold'em (936)?

## Problem formulation

Each hand is one episode of a two-player, zero-sum, imperfect-information game. From one agent's seat:

| Element | Definition |
|---|---|
| State | Both private cards, the public card and the betting history. The agent observes only its information set. |
| Actions | Kuhn: pass, bet. Leduc: fold, call/check, raise. |
| Transitions | The deals are random. The opponent's policy is part of the transition function from one seat. |
| Reward | Zero until the hand ends, then the chips won or lost. |
| Discount | γ = 1. Every hand ends after a few decisions, so returns are bounded. |

The setting is **partially observable** and **non-stationary** (the opponent learns at the same time).

## Methods

| Method | Type | Policy that is scored |
|---|---|---|
| Tabular Q-learning | Value-based, tabular | Greedy |
| REINFORCE with baseline | Policy gradient | Current softmax |
| DQN | Value-based, deep | Greedy |
| NFSP | Neural Fictitious Self-Play | Average-policy network |
| CFR+ | Equilibrium solver (reference, not a learner) | Average strategy |

The game engines, exploitability calculator, CFR+ and learners are original code (Python, NumPy, PyTorch, CPU only). OpenSpiel is used only to verify the numbers.

## Main results

Final exploitability in chips per hand (lower is better, 0 is equilibrium), mean ± 95% interval over 5 seeds, 10 million hands per game:

| Method | Kuhn | Leduc |
|---|---|---|
| Tabular Q-learning | 0.183 ± 0.046 | 1.335 ± 0.532 |
| REINFORCE | 0.218 ± 0.067 | 1.216 ± 0.384 |
| DQN | 0.267 ± 0.087 | 1.819 ± 0.896 |
| NFSP | **0.006 ± 0.001** | **0.244 ± 0.095** |
| CFR+ (reference) | 0.0000096 | 0.000079 |
| Uniform random | 0.46 | 2.37 |

NFSP gets closest of the four learners. Averaging a policy over training also helps a lot: time-averaged REINFORCE reaches 0.005 in Kuhn. The full analysis, ablations and limitations are in the course report.

## Setup

Python 3.11. No GPU is needed. Run all commands from the project root.

Windows (PowerShell):

```powershell
python -m venv .venv
.venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

Linux or macOS:

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

For a smaller CPU-only PyTorch download: `pip install torch --index-url https://download.pytorch.org/whl/cpu`.

## Quick check

Both commands finish in seconds and change no results.

```bash
python -m pytest -q
```

```bash
python -c "from poker_rl.games import load_tree; from poker_rl.exploitability import exploitability; from poker_rl.agents.baselines import random_policy; [print(g, exploitability(load_tree(g), random_policy(load_tree(g)))) for g in ('kuhn', 'leduc')]"
```

The first runs the unit tests. The second prints the exploitability of uniform random play (about 0.458 in Kuhn and 2.374 in Leduc).

## Reproduce the results

```bash
python -m experiments.run_cfr                     # CFR+ reference solutions
python -m experiments.run tuning --workers 10     # hyperparameter grid (seeds 100, 101)
python -m experiments.run main --workers 10       # reported runs (seeds 0-4, 10M hands per game)
python -m experiments.run ablations --workers 10  # NFSP eta, REINFORCE baseline
python -m experiments.export_policies             # final policies for the OpenSpiel check
python -m experiments.analyze                     # figures and tables in results/
```

Set `--workers` to suit your CPU. The main and ablation runs took several hours on a 20-thread laptop CPU. Training runs skip jobs whose output is already in `results/raw/`, so move that folder aside to train from scratch.

### Protocol

- Every learner gets 10 million hands per game.
- Hyperparameters come from a small grid on seeds 100 and 101 (`experiments/config.py`). Reported runs use seeds 0 to 4.
- The reported number is the last checkpoint, with 95% t-intervals.
- The time-averaged policy is reported alongside each scored policy.

### OpenSpiel verification

OpenSpiel has no Windows wheel, so this step was run in WSL (Ubuntu), after `export_policies`:

```bash
pip install open_spiel numpy
python experiments/openspiel_check.py
```

It loads the exported policies into OpenSpiel and compares exploitability and game value. The largest difference is 8.9e-16.

### Language-model stretch goal

```bash
python -m experiments.run_llm prompt   # print the Kuhn prompt
python -m experiments.run_llm score    # score stated strategies in results/llm/stated/
python -m experiments.run_llm sample   # sampled actions via the Anthropic API
```

`sample` needs `pip install anthropic` and an `ANTHROPIC_API_KEY`. The reported numbers use `score` only, with one stated strategy per model.

## Layout

| Path | Contents |
|---|---|
| `poker_rl/games/` | Kuhn and Leduc engines and the compiled game tree |
| `poker_rl/exploitability.py` | Exact best response, exploitability, head-to-head values |
| `poker_rl/cfr.py` | CFR and CFR+ |
| `poker_rl/agents/` | Tabular Q-learning, REINFORCE, DQN, NFSP, fixed baselines, self-play loop |
| `poker_rl/llm.py` | Prompts and scoring for the language-model stretch goal |
| `experiments/` | Settings, run scripts, figure and table generation |
| `tests/` | Unit tests |
| `results/` | Raw runs, figures, tables, OpenSpiel check, language-model output |
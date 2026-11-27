"""Experiment settings: budgets, hyperparameters, the tuning grid and the ablations.

Protocol (fixed before the reported runs):
  - Every method gets the same number of training hands per game (EPISODES).
  - Hyperparameters were picked from the small GRID below using TUNING_SEEDS only.
    The reported runs use REPORT_SEEDS, which were never used for tuning.
  - Each method is scored on one named policy (its "headline" policy) at the last checkpoint.
"""

EPISODES = {"kuhn": 10_000_000, "leduc": 10_000_000}
TUNING_EPISODES = {"kuhn": 1_000_000, "leduc": 3_000_000}
CHECKPOINTS = 60  # log-spaced evaluation points per run
AVG_EVERY = {"kuhn": 10, "leduc": 100}  # hands between snapshots for the time-averaged policy

REPORT_SEEDS = [0, 1, 2, 3, 4]
TUNING_SEEDS = [100, 101]

CFR_ITERATIONS = {"kuhn": 10_000, "leduc": 2_000}

METHODS = ["q_learning", "reinforce", "dqn", "nfsp"]

# Small grid, tried on both games with the tuning seeds. The first entry of each list is the
# starting point (for NFSP and DQN: the settings in Heinrich & Silver, 2016).
GRID = {
    "q_learning": [dict(alpha=0.1), dict(alpha=0.02), dict(alpha=0.5)],
    "reinforce": [dict(lr=0.05), dict(lr=0.01), dict(lr=0.2)],
    "dqn": [dict(lr=0.1), dict(lr=0.01), dict(lr=0.1, eps_start=0.2)],
    "nfsp": [
        dict(lr=0.1, sl_lr=0.005),
        dict(lr=0.01, sl_lr=0.005),
        dict(lr=0.1, sl_lr=0.01),
        dict(lr=0.01, sl_lr=0.01),
    ],
}

# Chosen settings: for each game and method, the grid entry with the lowest exploitability of the
# method's own scored policy, averaged over the last 5 checkpoints and the two tuning seeds
# (see results/tables/tuning.md).
HP = {
    "kuhn": {
        "q_learning": dict(alpha=0.5),
        "reinforce": dict(lr=0.01),
        "dqn": dict(lr=0.1),
        "nfsp": dict(lr=0.1, sl_lr=0.01),
    },
    "leduc": {
        "q_learning": dict(alpha=0.1),
        "reinforce": dict(lr=0.01),
        "dqn": dict(lr=0.01),
        "nfsp": dict(lr=0.1, sl_lr=0.01),
    },
}

# Ablations: (label, method, overrides applied on top of HP)
ABLATIONS = {
    "nfsp_eta": [("eta=0.5", "nfsp", dict(eta=0.5)), ("eta=1.0", "nfsp", dict(eta=1.0))],
    "reinforce_baseline": [("no baseline", "reinforce", dict(use_baseline=False))],
}


def label_of(overrides):
    return ",".join(f"{k}={v}" for k, v in sorted(overrides.items())) or "default"


def with_average(game, method, hp):
    """Track the time-averaged policy for the methods that are scored on their current policy."""
    hp = dict(hp)
    if method != "nfsp":
        hp["avg_every"] = AVG_EVERY[game]
    return hp


def main_jobs(games=("kuhn", "leduc")):
    return [
        dict(group="main", game=g, method=m, label=m, seed=s, episodes=EPISODES[g], hp=with_average(g, m, HP[g][m]))
        for g in games for m in METHODS for s in REPORT_SEEDS
    ]


def tuning_jobs(games=("kuhn", "leduc"), methods=METHODS):
    jobs = []
    for g in games:
        for m in methods:
            for overrides in GRID[m]:
                for s in TUNING_SEEDS:
                    jobs.append(dict(
                        group="tuning", game=g, method=m, label=f"{m}[{label_of(overrides)}]", seed=s,
                        episodes=TUNING_EPISODES[g], hp=with_average(g, m, overrides),
                    ))
    return jobs


def ablation_jobs(games=("kuhn", "leduc")):
    jobs = []
    for g in games:
        for name, variants in ABLATIONS.items():
            for label, m, overrides in variants:
                hp = with_average(g, m, {**HP[g][m], **overrides})
                for s in REPORT_SEEDS:
                    jobs.append(dict(
                        group=f"ablation_{name}", game=g, method=m, label=f"{m}[{label}]", seed=s,
                        episodes=EPISODES[g], hp=hp,
                    ))
    return jobs


SUITES = {"main": main_jobs, "tuning": tuning_jobs, "ablations": ablation_jobs}

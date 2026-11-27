"""Export a set of fixed policies and our exploitability numbers, for checking against OpenSpiel.

    python -m experiments.export_policies

Writes results/verification/policies_<game>.json. experiments/openspiel_check.py then loads
the same policies into OpenSpiel and recomputes every number independently.
"""
import json
from pathlib import Path

import numpy as np

from poker_rl.agents.baselines import always_bet_policy, random_policy
from poker_rl.exploitability import exploitability, policy_value
from poker_rl.games import load_tree

ROOT = Path(__file__).resolve().parent.parent / "results"


def collect(game):
    tree = load_tree(game)
    rng = np.random.default_rng(0)
    noisy = rng.random((tree.num_infosets, tree.num_actions)) * tree.legal_mask
    policies = {
        "uniform random": random_policy(tree),
        "always bet": always_bet_policy(tree),
        "random stochastic": noisy / noisy.sum(axis=1, keepdims=True),
    }
    cfr = ROOT / "raw" / "cfr" / f"{game}__cfr_plus.npz"
    if cfr.exists():
        policies["CFR+ average"] = np.load(cfr)["average"]
    for method in ("q_learning", "reinforce", "dqn", "nfsp"):
        path = ROOT / "raw" / "main" / f"{game}__{method}__s0.npz"
        if path.exists():
            data = np.load(path)
            for name in data.files:
                policies[f"{method} {name} (seed 0)"] = data[name]
    out = {"game": game, "num_infosets": tree.num_infosets, "policies": {}}
    for name, pol in policies.items():
        tree.check_policy(pol)
        out["policies"][name] = {
            "table": tree.policy_to_dict(pol),
            "exploitability": exploitability(tree, pol),
            "value": policy_value(tree, pol),
        }
    return out


if __name__ == "__main__":
    target = ROOT / "verification"
    target.mkdir(parents=True, exist_ok=True)
    for game in ("kuhn", "leduc"):
        data = collect(game)
        (target / f"policies_{game}.json").write_text(json.dumps(data))
        print(game, "exported", len(data["policies"]), "policies")

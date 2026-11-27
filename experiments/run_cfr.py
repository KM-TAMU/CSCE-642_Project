"""Solve both games with CFR+ (and plain CFR for comparison) and save the reference results.

    python -m experiments.run_cfr

Writes results/raw/cfr/<game>__<solver>.json (exploitability vs iteration) and a .npz with
the final average policy. The CFR+ average policy is the equilibrium reference for everything else.
"""
import json
import time
from multiprocessing import Pool
from pathlib import Path

import numpy as np

from experiments.config import CFR_ITERATIONS
from poker_rl.cfr import CFRSolver
from poker_rl.exploitability import exploitability, policy_value
from poker_rl.games import load_tree

OUT = Path(__file__).resolve().parent.parent / "results" / "raw" / "cfr"


def solve(args):
    game, plus = args
    name = "cfr_plus" if plus else "cfr"
    tree = load_tree(game)
    solver = CFRSolver(tree, plus=plus)
    total = CFR_ITERATIONS[game]
    eval_at = set(int(x) for x in np.unique(np.round(np.geomspace(1, total, 50))))
    log = {"game": game, "solver": name, "iterations": [], "average": [], "current": []}
    start = time.time()

    def record(s):
        log["iterations"].append(s.iteration)
        log["average"].append(exploitability(tree, s.average_policy()))
        log["current"].append(exploitability(tree, s.current_policy()))

    policy = solver.run(total, callback=record, eval_at=eval_at)
    log["seconds"] = time.time() - start
    log["game_value"] = policy_value(tree, policy)
    log["nodes_per_iteration"] = tree.num_nodes * 2
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / f"{game}__{name}.json").write_text(json.dumps(log))
    np.savez_compressed(OUT / f"{game}__{name}.npz", average=policy)
    return f"{game} {name}: exploitability {log['average'][-1]:.2e} after {total} iterations, value {log['game_value']:.5f}, {log['seconds']:.0f}s"


if __name__ == "__main__":
    with Pool(4) as pool:
        for line in pool.imap_unordered(solve, [(g, p) for g in ("kuhn", "leduc") for p in (True, False)]):
            print(line, flush=True)

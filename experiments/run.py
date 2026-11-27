"""Run a suite of self-play training jobs in parallel.

    python -m experiments.run main                 # the reported runs (4 methods x 2 games x 5 seeds)
    python -m experiments.run tuning               # the hyperparameter grid on the tuning seeds
    python -m experiments.run ablations
    python -m experiments.run main --games kuhn --workers 8

Each job writes results/raw/<group>/<game>__<label>__s<seed>.json (the exploitability curves)
and a .npz with the final policies. Finished jobs are skipped, so a run can be resumed.
"""
import argparse
import json
import os
import re
import time
from multiprocessing import Pool
from pathlib import Path

RESULTS = Path(__file__).resolve().parent.parent / "results" / "raw"


def job_path(job):
    label = re.sub(r"[^A-Za-z0-9_.=,\-\[\]]", "_", job["label"])
    return RESULTS / job["group"] / f"{job['game']}__{label}__s{job['seed']}.json"


def run_job(job):
    path = job_path(job)
    if path.exists():
        return str(path), 0.0
    import numpy as np
    import torch

    from poker_rl.agents import LEARNERS
    from poker_rl.agents.base import checkpoint_schedule, run_selfplay
    from poker_rl.games import load_tree
    from experiments.config import CHECKPOINTS

    torch.set_num_threads(1)
    tree = load_tree(job["game"])
    learner = LEARNERS[job["method"]](tree, seed=job["seed"], **job["hp"])
    log = run_selfplay(learner, job["episodes"], checkpoint_schedule(job["episodes"], CHECKPOINTS))
    policies = log.pop("final_policies")
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(path.with_suffix(".npz"), **policies)
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps({**job, **log}))
    os.replace(tmp, path)
    return str(path), log["seconds"]


def main():
    from experiments.config import SUITES

    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("suite", choices=sorted(SUITES))
    parser.add_argument("--games", nargs="+", default=["kuhn", "leduc"])
    parser.add_argument("--methods", nargs="+", default=None, help="only for the tuning suite")
    parser.add_argument("--workers", type=int, default=max(1, (os.cpu_count() or 2) - 4))
    args = parser.parse_args()

    kwargs = {"games": args.games}
    if args.suite == "tuning" and args.methods:
        kwargs["methods"] = args.methods
    jobs = SUITES[args.suite](**kwargs)
    todo = [j for j in jobs if not job_path(j).exists()]
    todo.sort(key=lambda j: -j["episodes"] * {"nfsp": 20, "dqn": 10, "reinforce": 3}.get(j["method"], 1))
    print(f"{args.suite}: {len(jobs)} jobs, {len(todo)} to run, {args.workers} workers", flush=True)
    start = time.time()
    with Pool(args.workers) as pool:
        for k, (path, seconds) in enumerate(pool.imap_unordered(run_job, todo), 1):
            print(f"[{k}/{len(todo)}] {Path(path).name}  {seconds:.0f}s  (elapsed {time.time() - start:.0f}s)", flush=True)
    print(f"done in {time.time() - start:.0f}s")


if __name__ == "__main__":
    main()

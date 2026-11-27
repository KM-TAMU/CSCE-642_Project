"""Shared pieces for the self-play learners.

Each learner controls both seats. Every information set belongs to one player, so the two
seats share nothing except code.

One episode is one hand. Reward is zero until the hand ends. No discounting.
"""
import math
import random
import time

import numpy as np

from poker_rl.exploitability import exploitability
from poker_rl.games.tree import CHANCE, DECISION


def inverse_sqrt_decay(start, end, scale, t):
    """Exploration schedule: start / sqrt(1 + t / scale), floored at `end`."""
    return max(end, start / math.sqrt(1.0 + t / scale))


class AveragePolicy:
    """Time average of a sequence of policies, done correctly for a sequential game.

    Averaging action probabilities information set by information set is wrong: the mixture of
    two strategies visits an information set in proportion to how often each strategy reaches
    it. So each snapshot is weighted by the player's own probability of reaching the
    information set (the same weighting CFR uses for its average strategy). The result plays
    exactly like "pick one of the snapshots uniformly at random and follow it for the hand".
    """

    def __init__(self, tree):
        self.tree = tree
        self.total = np.zeros((tree.num_infosets, tree.num_actions))
        self.count = 0
        # for each information set: the same player's previous information set and action
        parent = [None] * tree.num_infosets
        own_depth = [0] * tree.num_infosets

        def walk(n, last):
            if tree.kind[n] == DECISION:
                p, i = tree.player[n], tree.infoset[n]
                if last[p] is not None:
                    parent[i] = last[p]
                    own_depth[i] = own_depth[last[p][0]] + 1
                for a, c in zip(tree.acts[n], tree.kids[n]):
                    nxt = list(last)
                    nxt[p] = (i, a)
                    walk(c, nxt)
            elif tree.kind[n] == CHANCE:
                for c in tree.kids[n]:
                    walk(c, last)

        walk(0, [None, None])
        self._layers = []
        for d in range(1, max(own_depth) + 1):
            idx = [i for i in range(tree.num_infosets) if own_depth[i] == d]
            self._layers.append(
                (np.array(idx), np.array([parent[i][0] for i in idx]), np.array([parent[i][1] for i in idx]))
            )

    def own_reach(self, policy):
        reach = np.ones(self.tree.num_infosets)
        for idx, par, act in self._layers:
            reach[idx] = reach[par] * policy[par, act]
        return reach

    def add(self, policy):
        self.total += self.own_reach(policy)[:, None] * policy
        self.count += 1

    def policy(self):
        norm = self.total.sum(axis=1, keepdims=True)
        uniform = self.tree.uniform_policy()
        return np.where(norm > 0, self.total / np.where(norm > 0, norm, 1.0), uniform)


class Learner:
    """Base class. Subclasses implement act(), learn() and current_policy()."""

    headline = "current"  # name of the policy this method is scored on

    def __init__(self, tree, seed, avg_every=0):
        self.tree = tree
        self.seed = seed
        self.rng = random.Random(seed)
        self.np_rng = np.random.default_rng(seed)
        self.episodes = 0
        self.avg_every = avg_every
        self.average = AveragePolicy(tree) if avg_every else None

    # --- to implement ---------------------------------------------------------------------
    def act(self, infoset):
        raise NotImplementedError

    def learn(self, trajs, payoff0):
        raise NotImplementedError

    def current_policy(self):
        """Policy table (num_infosets x num_actions) the learner would play if training stopped now."""
        raise NotImplementedError

    def begin_episode(self):
        pass

    # --- shared ---------------------------------------------------------------------------
    def scored_policies(self):
        """Policies to evaluate at a checkpoint, by name."""
        out = {self.headline: self.current_policy()}
        if self.average is not None and self.average.count:
            out["time_average"] = self.average.policy()
        return out

    def train_episode(self):
        self.begin_episode()
        trajs, payoff0 = self.tree.sample_episode(self.act, self.rng)
        self.learn(trajs, payoff0)
        self.episodes += 1
        if self.average is not None and self.episodes % self.avg_every == 0:
            self.average.add(self.current_policy())


def checkpoint_schedule(total, points=60, first=100):
    """Log-spaced episode counts ending exactly at `total`."""
    grid = np.unique(np.round(np.geomspace(first, total, points)).astype(int))
    return [int(x) for x in grid]


def run_selfplay(learner, total_episodes, checkpoints=None, verbose=False):
    """Train by self-play and record exact exploitability at each checkpoint."""
    checkpoints = checkpoints or checkpoint_schedule(total_episodes)
    log = {"episodes": [], "curves": {}}
    start = time.time()
    for target in checkpoints:
        while learner.episodes < target:
            learner.train_episode()
        log["episodes"].append(target)
        for name, pol in learner.scored_policies().items():
            log["curves"].setdefault(name, []).append(exploitability(learner.tree, pol))
        if verbose:
            vals = "  ".join(f"{k}={v[-1]:.4f}" for k, v in log["curves"].items())
            print(f"  {target:>9,d} episodes  {vals}  ({time.time() - start:.0f}s)", flush=True)
    log["seconds"] = time.time() - start
    log["headline"] = learner.headline
    log["final_policies"] = learner.scored_policies()
    return log

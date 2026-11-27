"""Counterfactual regret minimization (Zinkevich et al., 2007) and CFR+ (Tammelin, 2014).

These are full-tree equilibrium solvers, not learners: every iteration walks the whole game
tree using the known rules and chance probabilities. We use CFR+ as the reference that the
RL agents are measured against.

CFR+ differs from CFR in three ways:
  1. regret matching+: cumulative regrets are clipped at zero after every update;
  2. the two players update in alternation instead of simultaneously;
  3. the average strategy weights iteration t by t (linear averaging).
"""
import numpy as np

from poker_rl.games.tree import CHANCE, TERMINAL


class CFRSolver:
    def __init__(self, tree, plus=True):
        self.tree = tree
        self.plus = plus
        nI, A = tree.num_infosets, tree.num_actions
        self.regret = np.zeros((nI, A))
        self.strategy_sum = np.zeros((nI, A))
        self.iteration = 0

    # --- strategies -----------------------------------------------------------------------
    def current_policy(self):
        """Regret matching: play in proportion to positive regret, uniform if there is none."""
        pos = np.maximum(self.regret, 0.0) * self.tree.legal_mask
        total = pos.sum(axis=1, keepdims=True)
        uniform = self.tree.uniform_policy()
        return np.where(total > 0, pos / np.where(total > 0, total, 1.0), uniform)

    def average_policy(self):
        total = self.strategy_sum.sum(axis=1, keepdims=True)
        uniform = self.tree.uniform_policy()
        return np.where(total > 0, self.strategy_sum / np.where(total > 0, total, 1.0), uniform)

    # --- one iteration --------------------------------------------------------------------
    def _walk(self, n, i, reach_i, reach_other, sigma, delta, weight):
        """Returns the value of node n to player i. Accumulates regrets for i's information sets."""
        t = self.tree
        k = t.kind[n]
        if k == TERMINAL:
            return t.utility[n] if i == 0 else -t.utility[n]
        if k == CHANCE:
            return sum(
                p * self._walk(c, i, reach_i, reach_other * p, sigma, delta, weight)
                for p, c in zip(t.probs[n], t.kids[n])
            )
        I = t.infoset[n]
        row = sigma[I]
        acts, kids = t.acts[n], t.kids[n]
        if t.player[n] != i:
            # No pruning of zero-probability branches: the average strategy below is weighted by
            # the player's own reach only, so every node must be visited on every iteration.
            return sum(
                row[a] * self._walk(c, i, reach_i, reach_other * row[a], sigma, delta, weight)
                for a, c in zip(acts, kids)
            )
        values = [self._walk(c, i, reach_i * row[a], reach_other, sigma, delta, weight) for a, c in zip(acts, kids)]
        node_value = sum(row[a] * v for a, v in zip(acts, values))
        d, s = delta[I], self.strategy_sum[I]
        for a, v in zip(acts, values):
            d[a] += reach_other * (v - node_value)  # counterfactual regret
            s[a] += weight * reach_i * row[a]
        return node_value

    def _update(self, players, weight):
        sigma = self.current_policy().tolist()
        delta = np.zeros_like(self.regret)
        for i in players:
            self._walk(0, i, 1.0, 1.0, sigma, delta, weight)
        self.regret += delta
        if self.plus:
            np.maximum(self.regret, 0.0, out=self.regret)

    def step(self):
        self.iteration += 1
        if self.plus:
            for i in (0, 1):  # alternating updates
                self._update((i,), weight=self.iteration)
        else:
            self._update((0, 1), weight=1.0)  # simultaneous updates

    def run(self, iterations, callback=None, eval_at=None):
        for _ in range(iterations):
            self.step()
            if callback is not None and (eval_at is None or self.iteration in eval_at):
                callback(self)
        return self.average_policy()

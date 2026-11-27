"""REINFORCE with a learned baseline (Williams, 1992).

A softmax policy with one logit per (information set, action), and a state-value baseline
V(s) per information set. After every hand, for each decision the player made,

    theta(s, .) += lr * (G - V(s)) * grad log pi(a | s),      V(s) += lr_v * (G - V(s)),

where G is the player's payoff for the hand (no discounting, reward only at the end).
The policy we score is the current softmax policy, which can be mixed.
"""
import math

import numpy as np

from poker_rl.agents.base import Learner


class Reinforce(Learner):
    headline = "current"

    def __init__(self, tree, seed, lr=0.05, lr_baseline=0.05, use_baseline=True, avg_every=0):
        super().__init__(tree, seed, avg_every)
        self.lr, self.lr_baseline, self.use_baseline = lr, lr_baseline, use_baseline
        self.legal = tree.info_legal
        self.theta = [[0.0] * len(legal) for legal in self.legal]  # logits over the legal actions
        self.probs = [[1.0 / len(legal)] * len(legal) for legal in self.legal]
        self.V = [0.0] * tree.num_infosets

    def act(self, i):
        r, acc = self.rng.random(), 0.0
        probs = self.probs[i]
        for j, p in enumerate(probs):
            acc += p
            if r < acc:
                return self.legal[i][j]
        return self.legal[i][-1]

    def learn(self, trajs, payoff0):
        for p, traj in enumerate(trajs):
            G = payoff0 if p == 0 else -payoff0
            for i, a in traj:
                theta, probs = self.theta[i], self.probs[i]
                j_taken = self.legal[i].index(a)
                advantage = G - self.V[i] if self.use_baseline else G
                step = self.lr * advantage
                for j in range(len(theta)):
                    theta[j] += step * ((1.0 if j == j_taken else 0.0) - probs[j])
                if self.use_baseline:
                    self.V[i] += self.lr_baseline * (G - self.V[i])
                top = max(theta)
                exp = [math.exp(t - top) for t in theta]
                total = sum(exp)
                self.probs[i] = [e / total for e in exp]

    def current_policy(self):
        pol = np.zeros((self.tree.num_infosets, self.tree.num_actions))
        for i, legal in enumerate(self.legal):
            pol[i, legal] = self.probs[i]
        return pol

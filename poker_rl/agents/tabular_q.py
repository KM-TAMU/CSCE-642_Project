"""Tabular Q-learning with epsilon-greedy exploration (Watkins & Dayan, 1992).

One Q-value per (information set, action). The update is the standard one,

    Q(s, a) <- Q(s, a) + alpha * [ r + max_a' Q(s', a') - Q(s, a) ],

where s' is the same player's next information set in the hand, or the end of the hand.
The opponent is just part of the environment. The policy we score is the greedy one, which is
deterministic.
"""
import numpy as np

from poker_rl.agents.base import Learner, inverse_sqrt_decay


class TabularQ(Learner):
    headline = "greedy"

    def __init__(self, tree, seed, alpha=0.1, eps_start=0.2, eps_end=0.02, eps_scale=10_000, avg_every=0):
        super().__init__(tree, seed, avg_every)
        self.alpha = alpha
        self.eps = (eps_start, eps_end, eps_scale)
        self.legal = tree.info_legal
        # tiny random initial values so that the first greedy choices are not all "first action"
        self.Q = [[self.rng.uniform(-1e-6, 1e-6) for _ in range(tree.num_actions)] for _ in range(tree.num_infosets)]
        self.epsilon = eps_start

    def begin_episode(self):
        self.epsilon = inverse_sqrt_decay(*self.eps, self.episodes)

    def act(self, i):
        legal = self.legal[i]
        if self.rng.random() < self.epsilon:
            return legal[int(self.rng.random() * len(legal))]
        q = self.Q[i]
        return max(legal, key=q.__getitem__)

    def learn(self, trajs, payoff0):
        Q, legal, alpha = self.Q, self.legal, self.alpha
        for p, traj in enumerate(trajs):
            target = payoff0 if p == 0 else -payoff0  # the last action of the hand gets the payoff
            for i, a in reversed(traj):
                q = Q[i]
                q[a] += alpha * (target - q[a])
                target = max(q[b] for b in legal[i])  # bootstrap value for the previous decision

    def current_policy(self):
        q = np.where(self.tree.legal_mask, np.array(self.Q), -np.inf)
        pol = np.zeros_like(q)
        pol[np.arange(len(q)), q.argmax(axis=1)] = 1.0
        return pol

"""Deep Q-Network (Mnih et al., 2015) trained by self-play.

Each seat has its own Q-network, replay buffer and target network. The input is a one-hot
encoding of the information set. The policy we score is the greedy one.

After each round of gradient steps we recompute the greedy action at every information set in
one batch. Acting during a hand is then a table lookup. It gives the same actions as a forward
pass per decision and is much faster on a CPU.
"""
import numpy as np
import torch
from torch import nn

from poker_rl.agents.base import Learner, inverse_sqrt_decay


def mlp(inputs, hidden, outputs):
    return nn.Sequential(nn.Linear(inputs, hidden), nn.ReLU(), nn.Linear(hidden, outputs))


class ReplayBuffer:
    """Circular buffer of (s, a, r, s') with s' = -1 at the end of a hand."""

    def __init__(self, capacity):
        self.capacity = capacity
        self.s = np.zeros(capacity, dtype=np.int64)
        self.a = np.zeros(capacity, dtype=np.int64)
        self.r = np.zeros(capacity, dtype=np.float32)
        self.s2 = np.zeros(capacity, dtype=np.int64)
        self.size = 0
        self.pos = 0

    def add(self, s, a, r, s2):
        k = self.pos
        self.s[k], self.a[k], self.r[k], self.s2[k] = s, a, r, s2
        self.pos = (k + 1) % self.capacity
        self.size = min(self.size + 1, self.capacity)

    def sample(self, batch, np_rng):
        idx = np_rng.integers(0, self.size, size=batch)
        return self.s[idx], self.a[idx], self.r[idx], self.s2[idx]


class QPlayer:
    """The DQN machinery for one seat. Also used as the best-response learner inside NFSP."""

    def __init__(self, features, legal_mask, np_rng, hidden=64, lr=0.01, batch=128, buffer_size=200_000, target_every=300):
        self.X = torch.as_tensor(features)
        self.mask = torch.as_tensor(legal_mask)
        self.np_rng = np_rng
        self.batch, self.target_every = batch, target_every
        self.net = mlp(features.shape[1], hidden, legal_mask.shape[1])
        self.target = mlp(features.shape[1], hidden, legal_mask.shape[1])
        self.target.load_state_dict(self.net.state_dict())
        self.opt = torch.optim.SGD(self.net.parameters(), lr=lr)
        self.buffer = ReplayBuffer(buffer_size)
        self.updates = 0
        self.greedy = None
        self.refresh()

    def refresh(self):
        with torch.no_grad():
            q = self.net(self.X).masked_fill(~self.mask, -float("inf"))
        self.greedy = q.argmax(dim=1).tolist()

    def update(self):
        if self.buffer.size < self.batch:
            return
        s, a, r, s2 = self.buffer.sample(self.batch, self.np_rng)
        s, a, r, s2 = torch.as_tensor(s), torch.as_tensor(a), torch.as_tensor(r), torch.as_tensor(s2)
        done = s2 < 0
        s2 = s2.clamp(min=0)
        with torch.no_grad():
            nxt = self.target(self.X[s2]).masked_fill(~self.mask[s2], -float("inf")).max(dim=1).values
            target = r + torch.where(done, torch.zeros_like(nxt), nxt)
        q = self.net(self.X[s]).gather(1, a.unsqueeze(1)).squeeze(1)
        loss = nn.functional.mse_loss(q, target)
        self.opt.zero_grad()
        loss.backward()
        self.opt.step()
        self.updates += 1
        if self.updates % self.target_every == 0:
            self.target.load_state_dict(self.net.state_dict())


class DQN(Learner):
    headline = "greedy"

    def __init__(
        self, tree, seed, hidden=64, lr=0.01, batch=128, buffer_size=200_000, target_every=300,
        train_every=128, updates_per_train=2, eps_start=0.06, eps_end=0.0, eps_scale=10_000, avg_every=0,
    ):
        super().__init__(tree, seed, avg_every)
        torch.manual_seed(seed)
        self.train_every, self.updates_per_train = train_every, updates_per_train
        self.eps = (eps_start, eps_end, eps_scale)
        self.epsilon = eps_start
        self.legal = tree.info_legal
        self.owner = tree.info_player
        self.local = np.zeros(tree.num_infosets, dtype=np.int64)  # row of each information set in its seat's table
        self.players = []
        for p in (0, 1):
            rows = tree.infosets_of[p]
            self.local[rows] = np.arange(len(rows))
            self.players.append(
                QPlayer(tree.features[rows], tree.legal_mask[rows], self.np_rng, hidden, lr, batch, buffer_size, target_every)
            )
        self.local = self.local.tolist()
        self.steps = 0
        self._next_train = train_every

    def begin_episode(self):
        self.epsilon = inverse_sqrt_decay(*self.eps, self.episodes)

    def act(self, i):
        if self.rng.random() < self.epsilon:
            legal = self.legal[i]
            return legal[int(self.rng.random() * len(legal))]
        return self.players[self.owner[i]].greedy[self.local[i]]

    def store(self, trajs, payoff0):
        local = self.local
        for p, traj in enumerate(trajs):
            buf = self.players[p].buffer
            last = len(traj) - 1
            for k, (i, a) in enumerate(traj):
                if k == last:
                    buf.add(local[i], a, payoff0 if p == 0 else -payoff0, -1)
                else:
                    buf.add(local[i], a, 0.0, local[traj[k + 1][0]])
            self.steps += len(traj)

    def learn(self, trajs, payoff0):
        self.store(trajs, payoff0)
        if self.steps >= self._next_train:
            self._next_train += self.train_every
            for player in self.players:
                for _ in range(self.updates_per_train):
                    player.update()
                player.refresh()

    def current_policy(self):
        pol = np.zeros((self.tree.num_infosets, self.tree.num_actions))
        for p, player in enumerate(self.players):
            pol[self.tree.infosets_of[p], player.greedy] = 1.0
        return pol

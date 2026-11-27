"""Neural Fictitious Self-Play (Heinrich & Silver, 2016).

Each seat has two networks:
  - a best-response network Q, trained by DQN on a circular replay buffer;
  - an average-policy network Pi, trained by supervised classification on a reservoir buffer
    of the seat's own best-response actions. Reservoir sampling keeps a uniform sample of the
    whole history, so Pi approximates the average of all past best responses.

At the start of each hand a seat plays epsilon-greedy(Q) with probability eta (the
anticipatory parameter) and Pi otherwise. Only actions chosen in best-response mode go into
the reservoir. The policy we score is Pi.
"""
import numpy as np
import torch
from torch import nn

from poker_rl.agents.base import inverse_sqrt_decay
from poker_rl.agents.dqn import DQN, mlp


class ActionBuffer:
    """(s, a) pairs. Reservoir sampling by default; a plain circular buffer if reservoir=False."""

    def __init__(self, capacity, reservoir=True):
        self.capacity, self.reservoir = capacity, reservoir
        self.s = np.zeros(capacity, dtype=np.int64)
        self.a = np.zeros(capacity, dtype=np.int64)
        self.size = 0
        self.seen = 0

    def add(self, s, a, rng):
        self.seen += 1
        if self.size < self.capacity:
            k = self.size
            self.size += 1
        elif self.reservoir:
            k = int(rng.random() * self.seen)  # keep with probability capacity / seen
            if k >= self.capacity:
                return
        else:
            k = (self.seen - 1) % self.capacity
        self.s[k], self.a[k] = s, a

    def sample(self, batch, np_rng):
        idx = np_rng.integers(0, self.size, size=batch)
        return self.s[idx], self.a[idx]


class NFSP(DQN):
    headline = "average_network"

    def __init__(
        self, tree, seed, eta=0.1, sl_lr=0.005, sl_buffer_size=2_000_000, reservoir=True,
        hidden=64, lr=0.1, batch=128, buffer_size=200_000, target_every=300,
        train_every=128, updates_per_train=2, eps_start=0.06, eps_end=0.0, eps_scale=10_000, avg_every=0,
    ):
        super().__init__(
            tree, seed, hidden, lr, batch, buffer_size, target_every, train_every, updates_per_train,
            eps_start, eps_end, eps_scale, avg_every=0,
        )
        self.eta = eta
        self.batch = batch
        self.avg_nets, self.avg_opts, self.sl_buffers, self.avg_probs = [], [], [], []
        for p in (0, 1):
            net = mlp(tree.features.shape[1], hidden, tree.num_actions)
            self.avg_nets.append(net)
            self.avg_opts.append(torch.optim.SGD(net.parameters(), lr=sl_lr))
            self.sl_buffers.append(ActionBuffer(sl_buffer_size, reservoir))
            self.avg_probs.append(None)
            self._refresh_average(p)
        self.best_response_mode = [False, False]

    def _refresh_average(self, p):
        player = self.players[p]
        with torch.no_grad():
            logits = self.avg_nets[p](player.X).masked_fill(~player.mask, -float("inf"))
            self.avg_probs[p] = torch.softmax(logits, dim=1).tolist()

    def begin_episode(self):
        self.epsilon = inverse_sqrt_decay(*self.eps, self.episodes)
        self.best_response_mode = [self.rng.random() < self.eta for _ in (0, 1)]

    def act(self, i):
        p = self.owner[i]
        if self.best_response_mode[p]:
            a = DQN.act(self, i)
            self.sl_buffers[p].add(self.local[i], a, self.rng)
            return a
        r, acc = self.rng.random(), 0.0
        probs = self.avg_probs[p][self.local[i]]
        for a, pr in enumerate(probs):
            acc += pr
            if r < acc:
                return a
        return self.legal[i][-1]

    def _update_average(self, p):
        buf = self.sl_buffers[p]
        if buf.size < self.batch:
            return
        s, a = buf.sample(self.batch, self.np_rng)
        s, a = torch.as_tensor(s), torch.as_tensor(a)
        player = self.players[p]
        logits = self.avg_nets[p](player.X[s]).masked_fill(~player.mask[s], -float("inf"))
        loss = nn.functional.cross_entropy(logits, a)
        self.avg_opts[p].zero_grad()
        loss.backward()
        self.avg_opts[p].step()

    def learn(self, trajs, payoff0):
        self.store(trajs, payoff0)
        if self.steps >= self._next_train:
            self._next_train += self.train_every
            for p, player in enumerate(self.players):
                for _ in range(self.updates_per_train):
                    player.update()
                    self._update_average(p)
                player.refresh()
                self._refresh_average(p)

    def average_policy(self):
        pol = np.zeros((self.tree.num_infosets, self.tree.num_actions))
        for p in (0, 1):
            pol[self.tree.infosets_of[p]] = np.array(self.avg_probs[p])
        pol *= self.tree.legal_mask
        return pol / pol.sum(axis=1, keepdims=True)

    def current_policy(self):
        return self.average_policy()

    def scored_policies(self):
        return {"average_network": self.average_policy(), "greedy_best_response": DQN.current_policy(self)}

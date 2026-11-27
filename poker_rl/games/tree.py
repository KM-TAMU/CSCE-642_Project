"""Compile a game into flat arrays so that solvers and learners can walk it quickly.

Both games are small enough to enumerate fully, so we build the whole tree once. Nodes are
numbered in depth-first order, so a parent always has a smaller index than its children.
Every decision node carries the id of its information set.
"""
import numpy as np

TERMINAL, CHANCE, DECISION = 0, 1, 2


class GameTree:
    def __init__(self, game):
        self.game = game
        self.name = game.name
        self.num_actions = game.num_actions
        # per node
        self.kind = []  # TERMINAL / CHANCE / DECISION
        self.player = []  # acting player at decision nodes, -1 otherwise
        self.infoset = []  # information-set id at decision nodes, -1 otherwise
        self.kids = []  # child node ids (decision nodes: aligned with self.acts)
        self.acts = []  # legal actions at decision nodes
        self.probs = []  # chance probabilities at chance nodes
        self.utility = []  # payoff to player 0 at terminal nodes
        self.depth = []
        # per information set
        self.info_keys = []
        self.info_player = []
        self.info_legal = []
        self.info_nodes = []
        self._info_index = {}

    # --- construction --------------------------------------------------------------------
    def _add(self, state, depth):
        n = len(self.kind)
        self.kind.append(None)
        self.player.append(-1)
        self.infoset.append(-1)
        self.kids.append([])
        self.acts.append([])
        self.probs.append([])
        self.utility.append(0.0)
        self.depth.append(depth)
        if state.is_terminal():
            self.kind[n] = TERMINAL
            self.utility[n] = state.returns()
        elif state.is_chance():
            self.kind[n] = CHANCE
            for outcome, p in state.chance_outcomes():
                self.probs[n].append(p)
                self.kids[n].append(self._add(state.child(outcome), depth + 1))
        else:
            self.kind[n] = DECISION
            p = state.current_player()
            key, legal = state.info_key(), state.legal_actions()
            i = self._info_index.get((p, key))
            if i is None:
                i = len(self.info_keys)
                self._info_index[(p, key)] = i
                self.info_keys.append(key)
                self.info_player.append(p)
                self.info_legal.append(legal)
                self.info_nodes.append([])
            assert self.info_legal[i] == legal, "legal actions must match inside an information set"
            self.info_nodes[i].append(n)
            self.player[n], self.infoset[n], self.acts[n] = p, i, legal
            for a in legal:
                self.kids[n].append(self._add(state.child(a), depth + 1))
        return n

    def _finish(self):
        self.num_nodes = len(self.kind)
        self.num_infosets = len(self.info_keys)
        A = self.num_actions
        self.legal_mask = np.zeros((self.num_infosets, A), dtype=bool)
        for i, legal in enumerate(self.info_legal):
            self.legal_mask[i, legal] = True
        self.info_player_arr = np.array(self.info_player)
        self.features = np.array([self.game.info_features(k) for k in self.info_keys], dtype=np.float32)
        # nodes grouped by depth, for bottom-up passes
        self.levels = [[] for _ in range(max(self.depth) + 1)]
        for n, d in enumerate(self.depth):
            self.levels[d].append(n)
        for nodes in self.info_nodes:
            assert len({self.depth[n] for n in nodes}) == 1, "information set spans several depths"
        # child lookup by action at decision nodes
        self.child_of = []
        for n in range(self.num_nodes):
            row = [-1] * A
            if self.kind[n] == DECISION:
                for a, c in zip(self.acts[n], self.kids[n]):
                    row[a] = c
            self.child_of.append(row)
        self.infosets_of = [np.flatnonzero(self.info_player_arr == p) for p in (0, 1)]

    # --- helpers --------------------------------------------------------------------------
    def info_id(self, player, key):
        return self._info_index[(player, key)]

    def uniform_policy(self):
        pol = self.legal_mask.astype(np.float64)
        return pol / pol.sum(axis=1, keepdims=True)

    def check_policy(self, policy):
        assert policy.shape == (self.num_infosets, self.num_actions)
        assert np.all(policy[~self.legal_mask] == 0), "probability on an illegal action"
        assert np.allclose(policy.sum(axis=1), 1.0, atol=1e-6), "rows must sum to 1"

    def policy_to_dict(self, policy):
        """{"player:key": [probabilities]} for export (e.g. to check against OpenSpiel)."""
        return {
            f"{self.info_player[i]}:{self.info_keys[i]}": [float(x) for x in policy[i]]
            for i in range(self.num_infosets)
        }

    def sample_episode(self, act, rng):
        """Play one hand. act(infoset) -> action.

        Returns (per-player list of (infoset, action), payoff to player 0).
        """
        kind, kids, infoset, child_of, player = self.kind, self.kids, self.infoset, self.child_of, self.player
        trajs = ([], [])
        n = 0
        while True:
            k = kind[n]
            if k == TERMINAL:
                return trajs, self.utility[n]
            if k == CHANCE:
                ch = kids[n]
                n = ch[int(rng.random() * len(ch))]  # both games deal uniformly
            else:
                i = infoset[n]
                a = act(i)
                trajs[player[n]].append((i, a))
                n = child_of[n][a]


def build_tree(game):
    tree = GameTree(game)
    tree._add(game.initial_state(), 0)
    tree._finish()
    for n in range(tree.num_nodes):  # sample_episode assumes uniform chance
        if tree.kind[n] == CHANCE:
            assert max(tree.probs[n]) - min(tree.probs[n]) < 1e-12
    return tree

"""Kuhn Poker (Kuhn, 1950).

Three cards (J=0, Q=1, K=2). Each player antes 1 chip and gets one private card.
One betting round with a single 1-chip bet. Actions: 0 = pass (check/fold), 1 = bet (bet/call).
"""
from itertools import permutations

PASS, BET = 0, 1
ACTION_CHARS = "pb"
TERMINAL_HISTORIES = ("pp", "bp", "bb", "pbp", "pbb")


class KuhnState:
    __slots__ = ("cards", "history")

    def __init__(self, cards=None, history=""):
        self.cards = cards  # (card of player 0, card of player 1), None before the deal
        self.history = history  # betting so far, e.g. "pb"

    def is_chance(self):
        return self.cards is None

    def is_terminal(self):
        return self.cards is not None and self.history in TERMINAL_HISTORIES

    def current_player(self):
        return len(self.history) % 2

    def legal_actions(self):
        return [PASS, BET]

    def chance_outcomes(self):
        deals = list(permutations(range(3), 2))
        return [(deal, 1.0 / len(deals)) for deal in deals]

    def child(self, action):
        if self.is_chance():
            return KuhnState(cards=action, history="")
        return KuhnState(self.cards, self.history + ACTION_CHARS[action])

    def returns(self):
        """Chips won by player 0 (player 1 gets the negative)."""
        h = self.history
        if h == "bp":  # player 1 folds to a bet
            return 1.0
        if h == "pbp":  # player 0 folds to a bet
            return -1.0
        stake = 1.0 if h == "pp" else 2.0
        return stake if self.cards[0] > self.cards[1] else -stake

    def info_key(self):
        """What the acting player knows: own card and the betting history."""
        return f"{self.cards[self.current_player()]}{self.history}"


class KuhnPoker:
    name = "kuhn"
    num_actions = 2
    action_names = ("pass", "bet")
    num_features = 7

    def initial_state(self):
        return KuhnState()

    @staticmethod
    def info_features(key):
        """One-hot card (3) + one-hot of each earlier action (2 slots x 2 actions)."""
        x = [0.0] * 7
        x[int(key[0])] = 1.0
        for slot, ch in enumerate(key[1:]):
            x[3 + 2 * slot + ACTION_CHARS.index(ch)] = 1.0
        return x

    @staticmethod
    def describe(key):
        card = "JQK"[int(key[0])]
        return f"{card} | {key[1:] or 'first to act'}"

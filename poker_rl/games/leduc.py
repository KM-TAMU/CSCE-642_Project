"""Leduc Hold'em (Southey et al., 2005), with the rules used by OpenSpiel.

Six cards: two each of J, Q, K (card c has rank c // 2). Each player antes 1 chip and gets one
private card. Two betting rounds; a public card is dealt between them. Raises are 2 chips in
round 1 and 4 chips in round 2, with at most two raises per round. At showdown a player who
pairs the public card wins; otherwise the higher rank wins.
Actions: 0 = fold, 1 = call/check, 2 = raise. Fold is only legal when facing a raise.
"""
from itertools import permutations

FOLD, CALL, RAISE = 0, 1, 2
ACTION_CHARS = "fcr"
RAISE_SIZE = (2, 4)
MAX_RAISES = 2
MAX_ACTIONS_PER_ROUND = 4  # longest round: check, raise, raise, call


def round_over(h):
    return len(h) >= 2 and h[-1] == "c"


def card_name(c):
    return "JQK"[int(c) // 2] + "ab"[int(c) % 2]


class LeducState:
    __slots__ = ("cards", "public", "rounds")

    def __init__(self, cards=None, public=None, rounds=("", "")):
        self.cards = cards  # private cards (player 0, player 1), None before the deal
        self.public = public  # public card, None until round 2
        self.rounds = rounds  # betting history of each round, e.g. ("crc", "r")

    # --- structure -------------------------------------------------------------------------
    def _round(self):
        return 0 if self.public is None else 1

    def _folded(self):
        return self.rounds[self._round()].endswith("f")

    def is_chance(self):
        if self.cards is None:
            return True
        return self.public is None and round_over(self.rounds[0])

    def is_terminal(self):
        if self.cards is None:
            return False
        if self._folded():
            return True
        return self.public is not None and round_over(self.rounds[1])

    def current_player(self):
        return len(self.rounds[self._round()]) % 2

    def legal_actions(self):
        h = self.rounds[self._round()]
        actions = []
        if h.endswith("r"):
            actions.append(FOLD)
        actions.append(CALL)
        if h.count("r") < MAX_RAISES:
            actions.append(RAISE)
        return actions

    def chance_outcomes(self):
        if self.cards is None:
            deals = list(permutations(range(6), 2))
            return [(deal, 1.0 / len(deals)) for deal in deals]
        left = [c for c in range(6) if c not in self.cards]
        return [(c, 1.0 / len(left)) for c in left]

    def child(self, action):
        if self.cards is None:
            return LeducState(cards=action)
        if self.is_chance():
            return LeducState(self.cards, action, self.rounds)
        r = self._round()
        rounds = list(self.rounds)
        rounds[r] += ACTION_CHARS[action]
        return LeducState(self.cards, self.public, tuple(rounds))

    # --- payoffs ---------------------------------------------------------------------------
    def _contributions(self):
        """Chips each player has put in the pot."""
        chips = [1, 1]
        for r, h in enumerate(self.rounds):
            for i, ch in enumerate(h):
                p = i % 2
                if ch == "c":
                    chips[p] = chips[1 - p]
                elif ch == "r":
                    chips[p] = chips[1 - p] + RAISE_SIZE[r]
        return chips

    def returns(self):
        """Chips won by player 0 (player 1 gets the negative)."""
        chips = self._contributions()
        if self._folded():
            h = self.rounds[self._round()]
            folder = (len(h) - 1) % 2
            return float(-chips[0]) if folder == 0 else float(chips[1])
        r0, r1, rp = self.cards[0] // 2, self.cards[1] // 2, self.public // 2
        if r0 == r1:
            return 0.0
        if r0 == rp:
            return float(chips[1])
        if r1 == rp:
            return float(-chips[0])
        return float(chips[1]) if r0 > r1 else float(-chips[0])

    def info_key(self):
        """What the acting player knows: own card, public card, and both betting histories."""
        pub = "-" if self.public is None else str(self.public)
        return f"{self.cards[self.current_player()]}|{pub}|{self.rounds[0]}|{self.rounds[1]}"


class LeducHoldem:
    name = "leduc"
    num_actions = 3
    action_names = ("fold", "call", "raise")
    num_features = 6 + 6 + 2 * MAX_ACTIONS_PER_ROUND * 2

    def initial_state(self):
        return LeducState()

    @staticmethod
    def info_features(key):
        """One-hot private card (6) + one-hot public card (6) + per-round action slots.

        Each round has 4 slots; each slot is one-hot over (call, raise). A fold ends the hand,
        so it never appears in an information set.
        """
        priv, pub, h1, h2 = key.split("|")
        x = [0.0] * LeducHoldem.num_features
        x[int(priv)] = 1.0
        if pub != "-":
            x[6 + int(pub)] = 1.0
        for r, h in enumerate((h1, h2)):
            base = 12 + r * MAX_ACTIONS_PER_ROUND * 2
            for slot, ch in enumerate(h):
                x[base + 2 * slot + (0 if ch == "c" else 1)] = 1.0
        return x

    @staticmethod
    def describe(key):
        priv, pub, h1, h2 = key.split("|")
        public = "-" if pub == "-" else card_name(pub)
        return f"{card_name(priv)} | public {public} | r1 {h1 or '-'} | r2 {h2 or '-'}"

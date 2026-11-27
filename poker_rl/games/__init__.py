from poker_rl.games.kuhn import KuhnPoker
from poker_rl.games.leduc import LeducHoldem
from poker_rl.games.tree import GameTree, build_tree

GAMES = {"kuhn": KuhnPoker, "leduc": LeducHoldem}


def load_tree(name):
    """Build the compiled game tree for 'kuhn' or 'leduc'."""
    return build_tree(GAMES[name]())

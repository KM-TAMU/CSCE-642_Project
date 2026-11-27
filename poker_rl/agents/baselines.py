"""Fixed opponents used for sanity checks and head-to-head play."""
import numpy as np


def random_policy(tree):
    """Uniform over the legal actions."""
    return tree.uniform_policy()


def always_bet_policy(tree):
    """Always take the most aggressive legal action (bet in Kuhn; raise, else call, in Leduc)."""
    pol = np.zeros((tree.num_infosets, tree.num_actions))
    for i, legal in enumerate(tree.info_legal):
        pol[i, max(legal)] = 1.0
    return pol

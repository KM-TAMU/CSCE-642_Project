"""Checks on the game engines, the exploitability calculator and the CFR solvers.

Reference numbers:
  - Kuhn Poker has 12 information sets and a game value of -1/18 for the first player (Kuhn, 1950).
  - Leduc Hold'em has 936 information sets when the six cards are told apart (as in OpenSpiel).
  - OpenSpiel's NashConv of the uniform random policy is 11/12 in Kuhn and 4.747222 in Leduc.
"""
import numpy as np
import pytest

from poker_rl.cfr import CFRSolver
from poker_rl.exploitability import best_response_policy, exploitability, head_to_head, nash_conv, policy_value
from poker_rl.games import load_tree
from poker_rl.games.tree import TERMINAL


@pytest.fixture(scope="module")
def kuhn():
    return load_tree("kuhn")


@pytest.fixture(scope="module")
def leduc():
    return load_tree("leduc")


def kuhn_equilibrium(tree, alpha):
    """Kuhn's closed-form equilibrium family, 0 <= alpha <= 1/3."""
    pol = np.zeros((tree.num_infosets, 2))

    def set_bet(player, key, p):
        pol[tree.info_id(player, key)] = [1 - p, p]

    # player 0, first action: bluff J with alpha, check Q, bet K with 3*alpha
    set_bet(0, "0", alpha)
    set_bet(0, "1", 0.0)
    set_bet(0, "2", 3 * alpha)
    # player 0 after check-bet: fold J, call Q with alpha + 1/3, call K
    set_bet(0, "0pb", 0.0)
    set_bet(0, "1pb", alpha + 1 / 3)
    set_bet(0, "2pb", 1.0)
    # player 1 after a check: bluff J with 1/3, check Q, bet K
    set_bet(1, "0p", 1 / 3)
    set_bet(1, "1p", 0.0)
    set_bet(1, "2p", 1.0)
    # player 1 facing a bet: fold J, call Q with 1/3, call K
    set_bet(1, "0b", 0.0)
    set_bet(1, "1b", 1 / 3)
    set_bet(1, "2b", 1.0)
    return pol


# --- game structure ----------------------------------------------------------------------------
def test_kuhn_size(kuhn):
    assert kuhn.num_infosets == 12
    assert [len(kuhn.infosets_of[p]) for p in (0, 1)] == [6, 6]
    assert sum(k == TERMINAL for k in kuhn.kind) == 30  # 6 deals x 5 terminal betting sequences


def test_leduc_size(leduc):
    assert leduc.num_infosets == 936
    assert [len(leduc.infosets_of[p]) for p in (0, 1)] == [468, 468]
    payoffs = {leduc.utility[n] for n in range(leduc.num_nodes) if leduc.kind[n] == TERMINAL}
    assert max(payoffs) == 13 and min(payoffs) == -13


def test_leduc_rank_only_count(leduc):
    """Suits never matter in Leduc; merging them leaves 288 information sets."""
    merged = set()
    for p, key in zip(leduc.info_player, leduc.info_keys):
        priv, pub, h1, h2 = key.split("|")
        merged.add((p, int(priv) // 2, pub if pub == "-" else int(pub) // 2, h1, h2))
    assert len(merged) == 288


def test_chance_probabilities_sum_to_one(kuhn, leduc):
    for tree in (kuhn, leduc):
        for n in range(tree.num_nodes):
            if tree.probs[n]:
                assert abs(sum(tree.probs[n]) - 1) < 1e-12


# --- exploitability ----------------------------------------------------------------------------
def test_uniform_policy_matches_openspiel(kuhn, leduc):
    assert nash_conv(kuhn, kuhn.uniform_policy()) == pytest.approx(11 / 12, abs=1e-9)
    assert nash_conv(leduc, leduc.uniform_policy()) == pytest.approx(4.747222222, abs=1e-6)


@pytest.mark.parametrize("alpha", [0.0, 0.1, 1 / 3])
def test_kuhn_closed_form_equilibrium(kuhn, alpha):
    pol = kuhn_equilibrium(kuhn, alpha)
    kuhn.check_policy(pol)
    assert exploitability(kuhn, pol) == pytest.approx(0.0, abs=1e-12)
    assert policy_value(kuhn, pol) == pytest.approx(-1 / 18, abs=1e-12)


def test_kuhn_off_equilibrium_is_exploitable(kuhn):
    assert exploitability(kuhn, kuhn_equilibrium(kuhn, 0.5)) > 1e-3  # alpha outside [0, 1/3]


def test_best_response_is_a_best_response(leduc):
    """Playing the computed best response must earn exactly the value the calculator reports."""
    rng = np.random.default_rng(0)
    pol = rng.random((leduc.num_infosets, leduc.num_actions)) * leduc.legal_mask
    pol /= pol.sum(axis=1, keepdims=True)
    base = policy_value(leduc, pol)
    gain0 = policy_value(leduc, best_response_policy(leduc, pol, 0)) - base
    gain1 = -policy_value(leduc, best_response_policy(leduc, pol, 1)) + base
    assert gain0 >= 0 and gain1 >= 0
    assert gain0 + gain1 == pytest.approx(nash_conv(leduc, pol), abs=1e-9)


def test_head_to_head_is_antisymmetric(kuhn):
    a, b = kuhn.uniform_policy(), kuhn_equilibrium(kuhn, 0.2)
    assert head_to_head(kuhn, a, b) == pytest.approx(-head_to_head(kuhn, b, a), abs=1e-12)
    assert head_to_head(kuhn, a, a) == pytest.approx(0.0, abs=1e-12)
    assert head_to_head(kuhn, b, a) > 0


# --- solvers -----------------------------------------------------------------------------------
def test_cfr_plus_solves_kuhn(kuhn):
    solver = CFRSolver(kuhn, plus=True)
    pol = solver.run(2000)
    kuhn.check_policy(pol)
    assert exploitability(kuhn, pol) < 1e-3
    assert policy_value(kuhn, pol) == pytest.approx(-1 / 18, abs=1e-3)
    # the solution must lie in Kuhn's family: P0 bets K three times as often as it bluffs J
    alpha = pol[kuhn.info_id(0, "0"), 1]
    assert 0 <= alpha <= 1 / 3 + 1e-2
    assert pol[kuhn.info_id(0, "2"), 1] == pytest.approx(3 * alpha, abs=2e-2)
    assert pol[kuhn.info_id(1, "0p"), 1] == pytest.approx(1 / 3, abs=2e-2)
    assert pol[kuhn.info_id(1, "1b"), 1] == pytest.approx(1 / 3, abs=2e-2)


def test_cfr_plus_beats_vanilla_cfr(kuhn):
    plus = exploitability(kuhn, CFRSolver(kuhn, plus=True).run(300))
    vanilla = exploitability(kuhn, CFRSolver(kuhn, plus=False).run(300))
    assert plus < vanilla


def test_cfr_plus_on_leduc(leduc):
    pol = CFRSolver(leduc, plus=True).run(100)
    leduc.check_policy(pol)
    assert exploitability(leduc, pol) < 0.05

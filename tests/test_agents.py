"""Checks on the learners, the time-averaged policy and the LLM scoring."""
import random

import numpy as np
import pytest

from poker_rl import llm
from poker_rl.agents import LEARNERS, always_bet_policy, random_policy
from poker_rl.agents.base import AveragePolicy, checkpoint_schedule, run_selfplay
from poker_rl.agents.nfsp import ActionBuffer
from poker_rl.exploitability import combine, exploitability, policy_value
from poker_rl.games import load_tree


@pytest.fixture(scope="module")
def kuhn():
    return load_tree("kuhn")


@pytest.fixture(scope="module")
def leduc():
    return load_tree("leduc")


def random_stochastic(tree, seed):
    rng = np.random.default_rng(seed)
    pol = rng.random((tree.num_infosets, tree.num_actions)) ** 3 * tree.legal_mask
    return pol / pol.sum(axis=1, keepdims=True)


def test_time_average_is_the_true_mixture(leduc):
    """The averaged policy must earn exactly the average of what the snapshots earn, in both seats."""
    snapshots = [random_stochastic(leduc, s) for s in (1, 2, 3)]
    opponent = random_stochastic(leduc, 9)
    avg = AveragePolicy(leduc)
    for pol in snapshots:
        avg.add(pol)
    mixed = avg.policy()
    leduc.check_policy(mixed)
    as_seat0 = policy_value(leduc, combine(leduc, mixed, opponent))
    as_seat1 = policy_value(leduc, combine(leduc, opponent, mixed))
    assert as_seat0 == pytest.approx(np.mean([policy_value(leduc, combine(leduc, p, opponent)) for p in snapshots]), abs=1e-12)
    assert as_seat1 == pytest.approx(np.mean([policy_value(leduc, combine(leduc, opponent, p)) for p in snapshots]), abs=1e-12)
    # averaging the probabilities information set by information set would be wrong
    naive = np.mean(snapshots, axis=0)
    assert abs(policy_value(leduc, combine(leduc, naive, opponent)) - as_seat0) > 1e-6


@pytest.mark.parametrize("method", sorted(LEARNERS))
def test_learner_runs_and_returns_valid_policies(kuhn, method):
    kwargs = {} if method == "nfsp" else {"avg_every": 10}
    learner = LEARNERS[method](kuhn, seed=0, **kwargs)
    log = run_selfplay(learner, 3000, checkpoints=[1000, 3000])
    assert log["episodes"] == [1000, 3000]
    assert log["headline"] in log["curves"]
    for pol in log["final_policies"].values():
        kuhn.check_policy(pol)
    assert all(0 <= v <= 1.0 for curve in log["curves"].values() for v in curve)


def test_runs_are_reproducible(kuhn):
    a = run_selfplay(LEARNERS["q_learning"](kuhn, seed=3), 2000, checkpoints=[2000])
    b = run_selfplay(LEARNERS["q_learning"](kuhn, seed=3), 2000, checkpoints=[2000])
    assert np.array_equal(a["final_policies"]["greedy"], b["final_policies"]["greedy"])


def test_reinforce_improves_on_random_play(kuhn):
    learner = LEARNERS["reinforce"](kuhn, seed=0, avg_every=10)
    log = run_selfplay(learner, 30_000, checkpoints=[30_000])
    assert log["curves"]["time_average"][-1] < 0.5 * exploitability(kuhn, random_policy(kuhn))


def test_reservoir_keeps_a_uniform_sample():
    rng = random.Random(0)
    buf = ActionBuffer(capacity=1000, reservoir=True)
    for i in range(20_000):
        buf.add(i, 0, rng)
    kept = buf.s[: buf.size]
    assert buf.size == 1000
    assert 8000 < kept.mean() < 12_000  # a sliding window would have a mean near 19,500
    window = ActionBuffer(capacity=1000, reservoir=False)
    for i in range(20_000):
        window.add(i, 0, rng)
    assert window.s.min() == 19_000


def test_checkpoint_schedule_ends_at_the_budget():
    grid = checkpoint_schedule(1_000_000, points=60)
    assert grid[-1] == 1_000_000 and grid == sorted(set(grid))


def test_baselines(kuhn):
    assert exploitability(kuhn, always_bet_policy(kuhn)) == pytest.approx(1 / 3, abs=1e-12)
    assert exploitability(kuhn, random_policy(kuhn)) == pytest.approx(11 / 24, abs=1e-12)


def test_llm_scoring():
    ids = [s[0] for s in llm.situation_ids()]
    assert len(ids) == 12 and all(i in llm.stated_prompt() for i in ids)
    equilibrium = {"P1_J_first": 0, "P1_Q_first": 0, "P1_K_first": 0, "P1_J_pb": 0, "P1_Q_pb": 1 / 3, "P1_K_pb": 1,
                   "P2_J_p": 1 / 3, "P2_Q_p": 0, "P2_K_p": 1, "P2_J_b": 0, "P2_Q_b": 1 / 3, "P2_K_b": 1}
    reply = "Here is my strategy:\n" + str(equilibrium).replace("'", '"')
    assert llm.evaluate_bet_probs(llm.parse_stated(reply))["exploitability"] == pytest.approx(0.0, abs=1e-12)
    always_bet = {i: 1.0 for i in ids}
    assert llm.evaluate_bet_probs(always_bet)["exploitability"] == pytest.approx(1 / 3, abs=1e-12)

"""Recompute our numbers with OpenSpiel (verification only; nothing here is used for training).

Needs `pip install open_spiel`, which has no Windows wheel. We ran it in WSL (Ubuntu):

    python experiments/openspiel_check.py

It loads each policy exported by experiments/export_policies.py into an OpenSpiel
TabularPolicy and compares OpenSpiel's exploitability and game value with ours.
It imports nothing from poker_rl, so the two computations share no code.
"""
import json
from pathlib import Path

import numpy as np
import pyspiel
from open_spiel.python import policy as policy_lib
from open_spiel.python.algorithms import expected_game_score, exploitability

ROOT = Path(__file__).resolve().parent.parent / "results" / "verification"
OPENSPIEL_NAME = {"kuhn": "kuhn_poker", "leduc": "leduc_poker"}


def our_key(game, state, deal, public, rounds):
    """Rebuild our information-set key from an OpenSpiel state we are walking ourselves."""
    p = state.current_player()
    if game == "kuhn":
        return f"{p}:{deal[p]}{rounds[0]}"
    pub = "-" if public is None else str(public)
    return f"{p}:{deal[p]}|{pub}|{rounds[0]}|{rounds[1]}"


def fill(game, state, table, pol, deal=(), public=None, rounds=("", ""), seen=None):
    """Walk OpenSpiel's game tree and copy our probabilities into its tabular policy."""
    if state.is_terminal():
        return
    if state.is_chance_node():
        for action, _ in state.chance_outcomes():
            child = state.child(action)
            if len(deal) < 2:
                fill(game, child, table, pol, deal + (action,), public, rounds, seen)
            else:
                fill(game, child, table, pol, deal, action, rounds, seen)
        return
    key = our_key(game, state, deal, public, rounds)
    info = state.information_state_string()
    if info not in seen:
        seen[info] = key
        row = pol.action_probability_array[pol.state_lookup[info]]
        row[:] = 0.0
        for action in state.legal_actions():
            row[action] = table[key][action]
    assert seen[info] == key, "information sets do not line up"
    chars = "pb" if game == "kuhn" else "fcr"
    r = 0 if public is None else 1
    for action in state.legal_actions():
        nxt = list(rounds)
        nxt[r] += chars[action]
        fill(game, state.child(action), table, pol, deal, public, tuple(nxt), seen)


def main():
    report = {}
    worst = 0.0
    for game in ("kuhn", "leduc"):
        data = json.loads((ROOT / f"policies_{game}.json").read_text())
        spiel = pyspiel.load_game(OPENSPIEL_NAME[game])
        rows = []
        for name, entry in data["policies"].items():
            pol = policy_lib.TabularPolicy(spiel)
            seen = {}
            fill(game, spiel.new_initial_state(), entry["table"], pol, seen=seen)
            assert len(seen) == len(pol.state_lookup) == data["num_infosets"]
            theirs = exploitability.exploitability(spiel, pol)
            nash_conv = exploitability.nash_conv(spiel, pol)
            value = expected_game_score.policy_value(spiel.new_initial_state(), [pol, pol])[0]
            diff = max(abs(theirs - entry["exploitability"]), abs(value - entry["value"]))
            worst = max(worst, diff)
            rows.append({
                "policy": name, "ours": entry["exploitability"], "openspiel": float(theirs),
                "openspiel_nash_conv": float(nash_conv), "our_value": entry["value"],
                "openspiel_value": float(value), "max_abs_diff": float(diff),
            })
            print(f"{game:5s} {name:42s} ours {entry['exploitability']:.8f}  openspiel {theirs:.8f}  diff {diff:.1e}")
        report[game] = {"num_infosets": len(pol.state_lookup), "rows": rows}
        print(f"{game}: {len(pol.state_lookup)} information sets in OpenSpiel, {data['num_infosets']} in ours")
    report["worst_abs_diff"] = worst
    report["openspiel_version"] = getattr(pyspiel, "__version__", "unknown")
    (ROOT / "openspiel_check.json").write_text(json.dumps(report, indent=1))
    print(f"largest difference anywhere: {worst:.2e}")
    assert worst < 1e-6, "our numbers disagree with OpenSpiel"


if __name__ == "__main__":
    main()

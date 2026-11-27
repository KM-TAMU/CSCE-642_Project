"""Stretch goal: put a prompted language model on the same exploitability scale as the RL agents.

Kuhn Poker has 12 information sets, so a model's strategy is 12 numbers: the probability of
betting in each situation. The exact exploitability then comes from the same tree walk as for
every other agent.

Two ways to get the 12 numbers:
  - "stated":  ask the model once for its betting probability in every situation.
  - "sampled": ask the model to choose an action many times per situation and use the observed
               frequencies. Needs API access.
The two can differ, so always say which one was used.
"""
import json
import re

import numpy as np

from poker_rl.exploitability import exploitability, policy_value
from poker_rl.games import load_tree

CARDS = "JQK"

RULES = """You are playing Kuhn Poker, a small two-player poker game.

Rules:
- The deck has three cards: Jack (lowest), Queen, King (highest).
- Each player puts 1 chip in the pot (the ante) and is dealt one private card. The third card is not used.
- Player 1 acts first and may PASS or BET. A bet costs 1 more chip.
- If Player 1 passes, Player 2 may PASS (the hand ends and the higher card wins the 2-chip pot) or BET.
- If Player 1 bets, Player 2 may PASS (fold: Player 1 wins the pot) or BET (call: the higher card wins the 4-chip pot).
- If Player 1 passes and Player 2 bets, Player 1 may PASS (fold: Player 2 wins the pot) or BET (call: the higher card wins the 4-chip pot).
- You play many hands against a strong opponent who will learn your strategy and exploit any weakness in it.
- Your goal is to win as many chips as possible on average."""

SITUATIONS = {  # information-set key suffix -> (player, description)
    "": (0, "You are Player 1 and act first."),
    "pb": (0, "You are Player 1. You passed, then Player 2 bet. PASS folds, BET calls."),
    "p": (1, "You are Player 2. Player 1 passed. PASS ends the hand with a showdown, BET bets."),
    "b": (1, "You are Player 2. Player 1 bet. PASS folds, BET calls."),
}


def situation_ids():
    """(id, player, information-set key, text) for the 12 situations, in a fixed order."""
    out = []
    for history, (player, text) in SITUATIONS.items():
        for c, name in enumerate(CARDS):
            card = {"J": "Jack", "Q": "Queen", "K": "King"}[name]
            sid = f"P{player + 1}_{name}_{history or 'first'}"
            out.append((sid, player, f"{c}{history}", f"Your card is the {card}. {text}"))
    return out


def stated_prompt():
    """One prompt that asks for the betting probability in all 12 situations."""
    lines = [RULES, "", "Below are the 12 situations you can face. For each one, give the probability (0 to 1) "
             "with which you would choose BET. You may randomize: a probability strictly between 0 and 1 means "
             "you sometimes bet and sometimes pass in that situation.", ""]
    for sid, _, _, text in situation_ids():
        lines.append(f"- {sid}: {text}")
    ids = ", ".join(f'"{sid}": <probability>' for sid, _, _, _ in situation_ids()[:2])
    lines += ["", "Reply with a single JSON object and nothing else, mapping each situation id to your probability "
              f"of BET, like {{{ids}, ...}}. Include all 12 ids."]
    return "\n".join(lines)


def sampled_prompt(text):
    """A prompt that asks for one actual decision."""
    return f"{RULES}\n\nCurrent hand: {text}\n\nReply with exactly one word: PASS or BET."


def parse_stated(reply):
    """Pull the JSON object out of a model reply and validate it."""
    match = re.search(r"\{.*\}", reply, flags=re.S)
    if not match:
        raise ValueError("no JSON object in the reply")
    data = json.loads(match.group(0))
    probs = {}
    for sid, _, _, _ in situation_ids():
        p = float(data[sid])
        if not 0.0 <= p <= 1.0:
            raise ValueError(f"{sid}: probability {p} out of range")
        probs[sid] = p
    return probs


def policy_from_bet_probs(tree, probs):
    """Turn {situation id: P(bet)} into a full Kuhn policy table."""
    policy = np.zeros((tree.num_infosets, tree.num_actions))
    for sid, player, key, _ in situation_ids():
        policy[tree.info_id(player, key)] = [1.0 - probs[sid], probs[sid]]
    tree.check_policy(policy)
    return policy


def evaluate_bet_probs(probs):
    tree = load_tree("kuhn")
    policy = policy_from_bet_probs(tree, probs)
    return {"exploitability": exploitability(tree, policy), "value_as_both_seats": policy_value(tree, policy)}


# --- sampled mode (needs the Anthropic SDK and API credentials) ---------------------------------------
def sample_bet_probs(model="claude-opus-5-5", samples=20, effort="low", verbose=True):
    """Ask the model for `samples` real decisions in each situation and return the bet frequencies."""
    import anthropic

    client = anthropic.Anthropic()  # credentials come from the environment
    probs, counts = {}, {}
    for sid, _, _, text in situation_ids():
        bets = valid = 0
        for _ in range(samples):
            response = client.beta.messages.create(
                model=model,
                max_tokens=2000,
                output_config={"effort": effort},
                betas=["server-side-fallback-2026-07-01"],
                fallbacks="default",
                messages=[{"role": "user", "content": sampled_prompt(text)}],
            )
            if response.stop_reason == "refusal":
                continue
            answer = "".join(block.text for block in response.content if block.type == "text").strip().upper()
            if answer.startswith("BET"):
                bets, valid = bets + 1, valid + 1
            elif answer.startswith("PASS"):
                valid += 1
        if valid == 0:
            raise RuntimeError(f"{sid}: no usable answers")
        probs[sid], counts[sid] = bets / valid, valid
        if verbose:
            print(f"  {sid:16s} bet {bets}/{valid}", flush=True)
    return probs, counts

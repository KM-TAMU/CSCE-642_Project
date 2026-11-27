"""Stretch goal: exact exploitability of prompted language models in Kuhn Poker.

    python -m experiments.run_llm prompt                 # print the "stated strategy" prompt
    python -m experiments.run_llm score                  # score every reply saved in results/llm/stated/
    python -m experiments.run_llm sample --model claude-opus-5-5 --samples 20   # needs API access

Stated mode: paste the prompt into a model, save its JSON reply as results/llm/stated/<name>.json
(either the raw 12-number object, or {"model": ..., "note": ..., "reply": {...}}), then run `score`.
Sampled mode asks for real decisions through the Anthropic API and saves the observed frequencies
to results/llm/sampled/<model>.json; `score` picks those up too.
"""
import argparse
import json
from pathlib import Path

from poker_rl import llm

ROOT = Path(__file__).resolve().parent.parent / "results" / "llm"


def score():
    results = []
    for mode in ("stated", "sampled"):
        for path in sorted((ROOT / mode).glob("*.json")):
            data = json.loads(path.read_text())
            reply = data.get("reply", data)
            probs = llm.parse_stated(json.dumps(reply))
            entry = {"model": data.get("model", path.stem), "mode": mode, "note": data.get("note", ""),
                     "bet_probabilities": probs, **llm.evaluate_bet_probs(probs)}
            if "samples_per_situation" in data:
                entry["samples_per_situation"] = data["samples_per_situation"]
            results.append(entry)
            print(f"{entry['model']:28s} {mode:8s} exploitability {entry['exploitability']:.4f}")
    results.sort(key=lambda r: r["exploitability"])
    out = {"prompt": llm.stated_prompt(), "situations": [s[0] for s in llm.situation_ids()], "results": results}
    ROOT.mkdir(parents=True, exist_ok=True)
    (ROOT / "kuhn_llm_results.json").write_text(json.dumps(out, indent=1))


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest="command", required=True)
    sub.add_parser("prompt")
    sub.add_parser("score")
    sample = sub.add_parser("sample")
    sample.add_argument("--model", default="claude-opus-5-5")
    sample.add_argument("--samples", type=int, default=20)
    args = parser.parse_args()
    if args.command == "prompt":
        print(llm.stated_prompt())
    elif args.command == "score":
        score()
    else:
        probs, counts = llm.sample_bet_probs(args.model, args.samples)
        target = ROOT / "sampled"
        target.mkdir(parents=True, exist_ok=True)
        (target / f"{args.model}.json").write_text(json.dumps({
            "model": args.model, "note": f"observed frequencies, {args.samples} decisions per situation",
            "samples_per_situation": counts, "reply": probs,
        }, indent=1))
        score()


if __name__ == "__main__":
    main()

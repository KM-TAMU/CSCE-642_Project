"""Turn the raw runs into the figures and tables used in the report.

    python -m experiments.analyze

Reads results/raw/** and writes results/figures/*.{png,pdf}, results/tables/*.{md,tex} and
results/summary.json. Confidence intervals are 95% t-intervals over seeds (t = 2.776 for 5 seeds).
"""
import json
from collections import defaultdict
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy import stats

from experiments.config import ABLATIONS, GRID, HP, METHODS, REPORT_SEEDS, label_of
from poker_rl.agents.baselines import always_bet_policy, random_policy
from poker_rl.exploitability import exploitability, head_to_head
from poker_rl.games import load_tree

ROOT = Path(__file__).resolve().parent.parent / "results"
RAW, FIG, TAB = ROOT / "raw", ROOT / "figures", ROOT / "tables"

GAME_TITLE = {"kuhn": "Kuhn Poker (12 information sets)", "leduc": "Leduc Hold'em (936 information sets)"}
NAME = {"q_learning": "Tabular Q-learning", "reinforce": "REINFORCE", "dqn": "DQN", "nfsp": "NFSP"}
HEADLINE = {"q_learning": "greedy", "reinforce": "current", "dqn": "greedy", "nfsp": "average_network"}
POLICY_NAME = {
    "greedy": "greedy policy", "current": "current softmax policy", "average_network": "average-policy network",
    "time_average": "time-averaged policy", "greedy_best_response": "greedy best-response network",
}
# categorical slots in fixed order (colour follows the method everywhere); line style is a second cue
COLOR = {"q_learning": "#2a78d6", "reinforce": "#eb6834", "dqn": "#1baf7a", "nfsp": "#eda100"}
STYLE = {"q_learning": "-", "reinforce": "--", "dqn": "-.", "nfsp": "-"}
MARK = {"q_learning": "o", "reinforce": "s", "dqn": "^", "nfsp": "D"}
INK, MUTED, GRID_C = "#0b0b0b", "#52514e", "#e6e5e0"

plt.rcParams.update({
    "font.size": 9, "axes.edgecolor": MUTED, "axes.labelcolor": INK, "xtick.color": MUTED, "ytick.color": MUTED,
    "axes.spines.top": False, "axes.spines.right": False, "axes.grid": True, "grid.color": GRID_C,
    "grid.linewidth": 0.6, "axes.axisbelow": True, "legend.frameon": False, "figure.dpi": 150,
    "savefig.bbox": "tight", "axes.titlesize": 10, "axes.titleweight": "bold", "lines.linewidth": 2,
})


# --- loading -----------------------------------------------------------------------------------
def load_group(group):
    runs = defaultdict(list)
    for path in sorted((RAW / group).glob("*.json")):
        run = json.loads(path.read_text())
        run["_path"] = path
        runs[(run["game"], run["label"])].append(run)
    return runs


def stack(runs, curve):
    runs = sorted(runs, key=lambda r: r["seed"])
    return np.array(runs[0]["episodes"]), np.array([r["curves"][curve] for r in runs])


def mean_ci(values):
    values = np.asarray(values, dtype=float)
    n = values.shape[0]
    mean = values.mean(axis=0)
    if n < 2:
        return mean, np.zeros_like(mean)
    half = stats.t.ppf(0.975, n - 1) * values.std(axis=0, ddof=1) / np.sqrt(n)
    return mean, half


def final_stats(runs, curve):
    _, y = stack(runs, curve)
    mean, half = mean_ci(y[:, -1])
    last5_mean, _ = mean_ci(y[:, -5:].mean(axis=1))
    return {"mean": float(mean), "ci": float(half), "min": float(y[:, -1].min()), "max": float(y[:, -1].max()),
            "last5_mean": float(last5_mean), "seeds": [float(v) for v in y[:, -1]], "n": int(y.shape[0])}


def fmt(s, digits=3):
    return f"{s['mean']:.{digits}f} ± {s['ci']:.{digits}f}"


def save(fig, name):
    FIG.mkdir(parents=True, exist_ok=True)
    fig.savefig(FIG / f"{name}.png", dpi=200)
    fig.savefig(FIG / f"{name}.pdf")
    plt.close(fig)


def write_table(name, header, rows, caption=""):
    TAB.mkdir(parents=True, exist_ok=True)
    md = ["| " + " | ".join(header) + " |", "|" + "---|" * len(header)]
    md += ["| " + " | ".join(str(c) for c in row) + " |" for row in rows]
    (TAB / f"{name}.md").write_text((f"{caption}\n\n" if caption else "") + "\n".join(md) + "\n", encoding="utf-8")
    esc = lambda c: str(c).replace("±", r"$\pm$").replace("%", r"\%").replace("_", r"\_").replace("η", r"$\eta$")
    tex = [r"\begin{tabular}{" + "l" + "r" * (len(header) - 1) + "}", r"\toprule",
           " & ".join(esc(h) for h in header) + r" \\", r"\midrule"]
    tex += [" & ".join(esc(c) for c in row) + r" \\" for row in rows]
    tex += [r"\bottomrule", r"\end{tabular}"]
    (TAB / f"{name}.tex").write_text("\n".join(tex) + "\n", encoding="utf-8")


def references(game):
    tree = load_tree(game)
    cfr = json.loads((RAW / "cfr" / f"{game}__cfr_plus.json").read_text())
    return tree, {
        "random": exploitability(tree, random_policy(tree)),
        "always_bet": exploitability(tree, always_bet_policy(tree)),
        "cfr_plus": cfr["average"][-1],
    }


def draw_curve(ax, x, y, color, style="-", label=None, seeds=True, marker=None):
    """Mean over seeds with a 95% CI band. The band is clipped to the range of the seeds."""
    mean, half = mean_ci(y)
    if seeds:
        for row in y:
            ax.plot(x, row, color=color, lw=0.6, alpha=0.28)
    lo, hi = np.maximum(mean - half, y.min(axis=0)), np.minimum(mean + half, y.max(axis=0))
    ax.fill_between(x, lo, hi, color=color, alpha=0.16, lw=0)
    ax.plot(x, mean, color=color, ls=style, label=label, marker=marker, markevery=6, ms=4.5,
            markeredgecolor="white", markeredgewidth=0.8)
    return float(y.min())


def draw_references(ax, refs, x_max, floor, which=("random", "always_bet", "cfr_plus")):
    """Reference levels. CFR+ sits far below the learners, so it is drawn at the bottom edge with its value."""
    text = {"random": "uniform random", "always_bet": "always bet"}
    levels = [k for k in which if k != "cfr_plus"]
    if len(levels) == 2 and abs(refs["random"] - refs["always_bet"]) < 0.05 * refs["random"]:
        ax.axhline(refs["random"], color=MUTED, lw=1, ls=":")
        ax.annotate(f"uniform random {refs['random']:.3g} / always bet {refs['always_bet']:.3g}", xy=(x_max, refs["random"]),
                    xytext=(-2, 3), textcoords="offset points", ha="right", va="bottom", fontsize=7.5, color=MUTED)
    else:
        for key in levels:
            above = key == "random" or len(levels) == 1
            ax.axhline(refs[key], color=MUTED, lw=1, ls=":")
            ax.annotate(f"{text[key]}: {refs[key]:.3g}", xy=(x_max, refs[key]), xytext=(-2, 3 if above else -3),
                        textcoords="offset points", ha="right", va="bottom" if above else "top", fontsize=7.5, color=MUTED)
    bottom = min(floor / 2.5, 0.05)
    ax.set_ylim(bottom=bottom)
    if "cfr_plus" in which:
        if refs["cfr_plus"] >= bottom:
            ax.axhline(refs["cfr_plus"], color=MUTED, lw=1, ls=(0, (5, 3)))
        ax.annotate(f"CFR+ reference: {refs['cfr_plus']:.1e} (below this axis) ↓", xy=(1, 0), xycoords="axes fraction",
                    xytext=(-3, 4), textcoords="offset points", ha="right", va="bottom", fontsize=7.5, color=MUTED)


def log_axes(ax, ylabel=True):
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlabel("training hands (episodes)")
    if ylabel:
        ax.set_ylabel("exploitability (chips per hand)")


# --- figures -----------------------------------------------------------------------------------
def fig_main(main, summary):
    """Headline comparison: every method scored on its own policy, plus the reference levels."""
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.2))
    for ax, game in zip(axes, ("kuhn", "leduc")):
        _, refs = references(game)
        summary[game]["references"] = refs
        floor = 1.0
        for m in METHODS:
            if (game, m) not in main:
                continue
            x, y = stack(main[(game, m)], HEADLINE[m])
            floor = min(floor, draw_curve(ax, x, y, COLOR[m], STYLE[m], f"{NAME[m]} ({POLICY_NAME[HEADLINE[m]]})", marker=MARK[m]))
        log_axes(ax)
        draw_references(ax, refs, x[-1], floor)
        ax.set_title(GAME_TITLE[game])
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=4, fontsize=8, bbox_to_anchor=(0.5, -0.06))
    fig.suptitle("Self-play learners vs. equilibrium: exploitability during training (mean of 5 seeds, 95% CI band, thin lines = seeds)",
                 fontsize=9.5, y=1.0)
    save(fig, "fig_main")


def fig_averaging(main, summary):
    """Current policy vs time-averaged policy, one panel per method and game."""
    fig, axes = plt.subplots(2, 4, figsize=(13, 6), sharey="row")
    floors = {}
    for r, game in enumerate(("kuhn", "leduc")):
        refs = summary[game]["references"]
        for c, m in enumerate(METHODS):
            ax = axes[r, c]
            if (game, m) not in main:
                continue
            other = "greedy_best_response" if m == "nfsp" else "time_average"
            x, y = stack(main[(game, m)], HEADLINE[m])
            x2, y2 = stack(main[(game, m)], other)
            if m == "nfsp":  # NFSP's own average is the solid line; its best-response network is the "current" one
                f1 = draw_curve(ax, x2, y2, MUTED, "--", POLICY_NAME[other], seeds=False)
                f2 = draw_curve(ax, x, y, COLOR[m], "-", POLICY_NAME[HEADLINE[m]], seeds=False)
            else:
                f1 = draw_curve(ax, x, y, MUTED, "--", POLICY_NAME[HEADLINE[m]], seeds=False)
                f2 = draw_curve(ax, x2, y2, COLOR[m], "-", POLICY_NAME[other], seeds=False)
            floors[game] = min(floors.get(game, 1.0), f1, f2)
            log_axes(ax, ylabel=(c == 0))
            ax.set_title(f"{NAME[m]} - {game.capitalize()}")
            ax.legend(loc="lower left", fontsize=7)
        for c in range(4):
            draw_references(axes[r, c], refs, x[-1], floors.get(game, 1.0), which=("random",))
    fig.suptitle("Does averaging help? Dashed grey = the policy the learner currently plays; solid colour = its average over training",
                 fontsize=9.5, y=1.0)
    fig.tight_layout()
    save(fig, "fig_averaging")


def fig_cfr(summary):
    fig, axes = plt.subplots(1, 2, figsize=(9, 3.6))
    for ax, game in zip(axes, ("kuhn", "leduc")):
        for solver, color, style, name in (("cfr", MUTED, "--", "CFR"), ("cfr_plus", COLOR["q_learning"], "-", "CFR+")):
            log = json.loads((RAW / "cfr" / f"{game}__{solver}.json").read_text())
            ax.plot(log["iterations"], log["average"], color=color, ls=style, label=f"{name} (average strategy)")
            summary[game][solver] = {"iterations": log["iterations"][-1], "exploitability": log["average"][-1],
                                     "game_value": log["game_value"], "seconds": log["seconds"]}
        ax.set_xscale("log")
        ax.set_yscale("log")
        ax.set_xlabel("full-tree iterations")
        ax.set_title(GAME_TITLE[game])
    axes[0].set_ylabel("exploitability (chips per hand)")
    axes[0].legend(fontsize=8)
    fig.suptitle("Equilibrium solvers (full game tree, known rules): not learners, shown as the reference", fontsize=9.5, y=1.02)
    save(fig, "fig_cfr")


def fig_ablation(main, group, title, name, base_method, base_label, summary):
    runs = load_group(f"ablation_{group}")
    if not runs:
        return
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.9))
    palette = [COLOR["q_learning"], COLOR["reinforce"], COLOR["dqn"]]
    out = {}
    for ax, game in zip(axes, ("kuhn", "leduc")):
        variants = [(base_label, main.get((game, base_method)))]
        variants += [(lab, runs.get((game, f"{m}[{lab}]"))) for lab, m, _ in ABLATIONS[group]]
        out[game] = {}
        floor = 1.0
        for k, (lab, rs) in enumerate(variants):
            if not rs:
                continue
            x, y = stack(rs, HEADLINE[base_method])
            floor = min(floor, draw_curve(ax, x, y, palette[k], ["-", "--", "-."][k], lab, seeds=False, marker="osD"[k]))
            out[game][lab] = final_stats(rs, HEADLINE[base_method])
        log_axes(ax)
        draw_references(ax, summary[game]["references"], x[-1], floor, which=("random",))
        ax.set_title(GAME_TITLE[game])
        ax.legend(loc="lower left", fontsize=8)
    fig.suptitle(title, fontsize=9.5, y=1.0)
    save(fig, name)
    summary["ablations"][group] = out


def final_policies(main, game):
    """Final headline policy of every method and seed."""
    out = {}
    for m in METHODS:
        if (game, m) in main:
            runs = sorted(main[(game, m)], key=lambda r: r["seed"])
            out[m] = [np.load(r["_path"].with_suffix(".npz"))[HEADLINE[m]] for r in runs]
    return out


def fig_head_to_head(main, summary):
    """Exact chips per hand of the row player against the column player (both seats, tree traversal)."""
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.6))
    for ax, game in zip(axes, ("kuhn", "leduc")):
        tree, _ = references(game)
        players = {"Random": [random_policy(tree)], "Always bet": [always_bet_policy(tree)],
                   "CFR+": [np.load(RAW / "cfr" / f"{game}__cfr_plus.npz")["average"]]}
        players.update({NAME[m]: pols for m, pols in final_policies(main, game).items()})
        names = list(players)
        M = np.zeros((len(names), len(names)))
        for i, a in enumerate(names):
            for j, b in enumerate(names):
                if i == j:
                    continue
                pa, pb = players[a], players[b]
                pairs = [(x, y) for x in pa for y in pb] if min(len(pa), len(pb)) == 1 else list(zip(pa, pb))
                M[i, j] = np.mean([head_to_head(tree, x, y) for x, y in pairs])
        lim = np.abs(M).max()
        im = ax.imshow(M, cmap="RdBu", vmin=-lim, vmax=lim)
        ax.set_xticks(range(len(names)), names, rotation=35, ha="right")
        ax.set_yticks(range(len(names)), names)
        ax.grid(False)
        for i in range(len(names)):
            for j in range(len(names)):
                if i != j:
                    ax.text(j, i, f"{M[i, j]:+.2f}", ha="center", va="center", fontsize=7.5,
                            color="white" if abs(M[i, j]) > 0.6 * lim else INK)
        ax.set_title(f"{game.capitalize()}: chips per hand won by the row player")
        fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
        summary[game]["head_to_head"] = {"players": names, "matrix": M.tolist()}
        rows = [[names[i]] + [("-" if i == j else f"{M[i, j]:+.3f}") for j in range(len(names))] for i in range(len(names))]
        write_table(f"head_to_head_{game}", ["row vs column"] + names, rows,
                    f"{game.capitalize()}: exact expected chips per hand won by the row player against the column player, averaged over both seats and over seeds.")
    fig.suptitle("Head-to-head play between final policies (blue = row player wins)", fontsize=9.5, y=1.0)
    fig.tight_layout()
    save(fig, "fig_head_to_head")


def fig_scaling(summary):
    """Final exploitability as a fraction of the uniform-random level, Kuhn vs Leduc."""
    fig, ax = plt.subplots(figsize=(6.4, 3.8))
    width = 0.2
    for k, m in enumerate(METHODS):
        vals, errs = [], []
        for game in ("kuhn", "leduc"):
            s = summary[game]["final"].get(m)
            ref = summary[game]["references"]["random"]
            vals.append(s["mean"] / ref if s else 0)
            errs.append(s["ci"] / ref if s else 0)
        xs = np.arange(2) + (k - 1.5) * width
        ax.bar(xs, vals, width * 0.9, yerr=errs, color=COLOR[m], label=NAME[m], error_kw={"ecolor": MUTED, "lw": 1})
        for xv, v in zip(xs, vals):
            ax.text(xv, v, f"{v:.2f}", ha="center", va="bottom", fontsize=7.5, color=INK)
    ax.set_xticks(range(2), ["Kuhn Poker\n(12 information sets)", "Leduc Hold'em\n(936 information sets)"])
    ax.set_ylabel("final exploitability / exploitability of random play")
    ax.grid(axis="x", visible=False)
    ax.legend(fontsize=8)
    ax.set_title("How far from equilibrium, relative to playing at random")
    save(fig, "fig_scaling")


def fig_llm(summary):
    path = ROOT / "llm" / "kuhn_llm_results.json"
    if not path.exists():
        return
    llm = json.loads(path.read_text())
    refs = summary["kuhn"]["references"]
    bars = [("Uniform random", refs["random"], MUTED), ("Always bet", refs["always_bet"], MUTED)]
    bars += [(f"{r['model']} (stated)", r["exploitability"], "#6250d6") for r in llm["results"]]
    bars += [(f"{NAME[m]}", summary["kuhn"]["final"][m]["mean"], COLOR[m]) for m in METHODS if m in summary["kuhn"]["final"]]
    bars += [("CFR+", refs["cfr_plus"], MUTED)]
    fig, ax = plt.subplots(figsize=(7.5, 0.34 * len(bars) + 1.2))
    names, vals, colors = zip(*bars)
    y = np.arange(len(bars))[::-1]
    ax.barh(y, vals, color=colors, height=0.62)
    for yy, v in zip(y, vals):
        ax.text(v, yy, f" {v:.3f}" if v >= 5e-4 else (" 0" if v < 1e-12 else f" {v:.0e}"), va="center", fontsize=8, color=INK)
    ax.set_yticks(y, names)
    ax.set_xlabel("exploitability in Kuhn Poker (chips per hand; 0 = equilibrium)")
    ax.grid(axis="y", visible=False)
    ax.set_title("Prompted language models on the same scale (self-reported strategies, one query each)")
    save(fig, "fig_llm")
    summary["llm"] = llm


# --- tables ------------------------------------------------------------------------------------
def tables(main, summary):
    rows = []
    for m in METHODS:
        row = [NAME[m]]
        for game in ("kuhn", "leduc"):
            if (game, m) not in main:
                row += ["-", "-"]
                continue
            other = "greedy_best_response" if m == "nfsp" else "time_average"
            head, alt = final_stats(main[(game, m)], HEADLINE[m]), final_stats(main[(game, m)], other)
            summary[game]["final"][m] = head
            summary[game]["final_other"][m] = {"policy": other, **alt}
            summary[game]["seconds"][m] = float(np.mean([r["seconds"] for r in main[(game, m)]]))
            row += [fmt(head), fmt(alt)]
        rows.append(row)
    for label, key in (("CFR+ (reference)", "cfr_plus"), ("Uniform random", "random"), ("Always bet", "always_bet")):
        rows.append([label, f"{summary['kuhn']['references'][key]:.2g}", "", f"{summary['leduc']['references'][key]:.2g}", ""])
    write_table("final_exploitability",
                ["Method", "Kuhn: scored policy", "Kuhn: other policy", "Leduc: scored policy", "Leduc: other policy"], rows,
                "Final exploitability (chips per hand), mean ± 95% CI over 5 seeds. 'Scored policy' is greedy for Q-learning and DQN, "
                "the current softmax for REINFORCE and the average-policy network for NFSP. 'Other policy' is the time-averaged policy "
                "(for NFSP: the greedy best-response network).")

    tuning = load_group("tuning")
    rows = []
    for game in ("kuhn", "leduc"):
        for m in METHODS:
            for overrides in GRID[m]:
                runs = tuning.get((game, f"{m}[{label_of(overrides)}]"))
                if not runs:
                    continue
                s = final_stats(runs, HEADLINE[m])
                chosen = "yes" if all(HP[game][m].get(k) == v for k, v in overrides.items()) and len(HP[game][m]) == len(overrides) else ""
                rows.append([game, NAME[m], label_of(overrides), f"{s['last5_mean']:.3f}", f"{s['mean']:.3f}", chosen])
    if rows:
        write_table("tuning", ["Game", "Method", "Setting", "Mean of last 5 checkpoints", "Final", "Chosen"], rows,
                    "Tuning grid on the two tuning seeds (100, 101), scored on each method's own policy. "
                    "Selection used the mean of the last 5 checkpoints.")

    check = ROOT / "verification" / "openspiel_check.json"
    if check.exists():
        data = json.loads(check.read_text())
        rows = [[g, r["policy"], f"{r['ours']:.8f}", f"{r['openspiel']:.8f}", f"{r['max_abs_diff']:.1e}"]
                for g in ("kuhn", "leduc") for r in data[g]["rows"]]
        write_table("openspiel_check", ["Game", "Policy", "Our exploitability", "OpenSpiel", "Largest difference"], rows,
                    "Our evaluator against OpenSpiel on the same policies (difference covers exploitability and game value).")
        summary["openspiel_check"] = {"worst_abs_diff": data["worst_abs_diff"], "policies": len(rows)}


def main():
    main_runs = load_group("main")
    summary = {g: {"final": {}, "final_other": {}, "seconds": {}} for g in ("kuhn", "leduc")}
    summary["ablations"] = {}
    summary["seeds"] = REPORT_SEEDS
    fig_main(main_runs, summary)
    fig_cfr(summary)
    tables(main_runs, summary)
    fig_averaging(main_runs, summary)
    fig_ablation(main_runs, "nfsp_eta", "NFSP anticipatory parameter (average-policy network scored). "
                 "eta = 1 always plays the best response, i.e. DQN with a supervised average", "fig_nfsp_eta", "nfsp", "eta=0.1", summary)
    fig_ablation(main_runs, "reinforce_baseline", "REINFORCE with and without the learned baseline (current softmax policy scored)",
                 "fig_reinforce_baseline", "reinforce", "with baseline", summary)
    fig_head_to_head(main_runs, summary)
    fig_scaling(summary)
    fig_llm(summary)
    (ROOT / "summary.json").write_text(json.dumps(summary, indent=1))
    print("figures:", sorted(p.name for p in FIG.glob("*.png")))
    print("tables:", sorted(p.name for p in TAB.glob("*.md")))


if __name__ == "__main__":
    main()

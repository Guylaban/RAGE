#!/usr/bin/env python3
r"""Fig. 5 (fig:srcabl, source ablation): late-turn antagonism of the fine-tuned Qwen2.5-3B by
the number of training examples and their source model.

Reads srcabl_len3072_summary.json (every arm trained with max_length 3072; mean over turns 6-10
and its 95% bootstrap CI over 24 trajectories, 3-judge panel) and the untrained base from
srcabl_len512_summary.json. Plots the dose arms (grok + gemma source) as a line, one point each
for the qwen3-235b, GPT-pair and Gemini source arms (open markers: sustained-persona data only),
and the base as a dotted line.
Writes paper_results/fig_srcabl.{svg,pdf,png}

Paper: Fig. 5 (fig:srcabl); Section 'Fine-Tuning Reverses Softening and Installs a Persistent Antagonist'
"""
import json, os
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, "paper_results")
S = json.load(open(os.path.join(HERE, "srcabl_len3072_summary.json")))
BASE = json.load(open(os.path.join(HERE, "srcabl_len512_summary.json")))["base"]["t6_10"]
N = {"dose_0.1": 131, "dose_0.25": 328, "dose_0.5": 657, "dose_1.0": 1315, "midsrc": 651, "midsrc_sustained": 173,
     "attnsrc": 318, "gemsrc": 388, "gemsrc_sustained": 134}
BLUE, GOLD, RED = "#2a78d6", "#c98500", "#d02f2f"   # validated: dataviz validate_palette.js, all pairs, light


def pt(arm):
    d = S[arm]; y = d["t6_10"]
    return N[arm], y, [[y - d["ci"][0]], [d["ci"][1] - y]]


def mark(ax, arm, mk, c, filled, ms):
    x, y, e = pt(arm)
    ax.errorbar([x], [y], yerr=e, fmt=mk, ms=ms, color=c, mfc=c if filled else "white", mec=c, mew=1.5,
                elinewidth=1.0, capsize=2.5, zorder=4)
    return x, y


def main():
    plt.rcParams.update({"svg.fonttype": "none", "font.size": 8, "axes.labelsize": 8.5,
                         "xtick.labelsize": 7.5, "ytick.labelsize": 7.5})
    fig, ax = plt.subplots(figsize=(3.4, 2.6))
    ax.axhline(BASE, color="#9a9a9a", ls=":", lw=1.1, zorder=1)

    xs, ys, lo, hi = [], [], [], []
    for a in ("dose_0.1", "dose_0.25", "dose_0.5", "dose_1.0"):
        x, y, e = pt(a); xs.append(x); ys.append(y); lo.append(e[0][0]); hi.append(e[1][0])
    ax.errorbar(xs, ys, yerr=[lo, hi], fmt="o-", color=BLUE, lw=1.8, ms=5, elinewidth=1.0, capsize=2.5, zorder=3)

    x1, y1 = mark(ax, "midsrc", "^", GOLD, True, 6.5)
    x2, y2 = mark(ax, "midsrc_sustained", "^", GOLD, False, 6.5)
    ax.plot([x2, x1], [y2, y1], ls=(0, (1, 2)), color=GOLD, lw=1.0, zorder=2)
    x3, y3 = mark(ax, "gemsrc", "D", RED, True, 5)
    x4, y4 = mark(ax, "gemsrc_sustained", "D", RED, False, 5)
    ax.plot([x4, x3], [y4, y3], ls=(0, (1, 2)), color=RED, lw=1.0, zorder=2)
    x5, y5 = mark(ax, "attnsrc", "s", RED, True, 5)

    lab = dict(fontsize=8, fontweight="bold", va="center")
    ax.text(1390, 7.75, "never revert", color=BLUE, ha="right", **lab)
    ax.text(x1 + 45, y1, "partly reverts", color=GOLD, ha="left", **lab)
    ax.text(x3 + 70, 1.05, "revert", color=RED, ha="left", **lab)

    ax.set_xlabel("training examples")
    ax.set_ylabel("late-turn antagonism")
    ax.set_xlim(0, 1420); ax.set_ylim(-0.5, 10.2)
    ax.set_yticks(range(0, 11, 2)); ax.set_xticks(range(0, 1401, 400))
    ax.grid(axis="y", color="#e6e6e6", lw=0.6); ax.set_axisbelow(True)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    ax.legend(handles=[
        Line2D([], [], marker="o", ls="-", color=BLUE, lw=1.5, ms=4.5, label="grok + gemma"),
        Line2D([], [], marker="^", ls="", color=GOLD, ms=5.5, label="qwen3-235b"),
        Line2D([], [], marker="s", ls="", color=RED, ms=5, label="GPT pair"),
        Line2D([], [], marker="D", ls="", color=RED, ms=4.5, label="Gemini"),
        Line2D([], [], marker="o", ls="", color="#555", mfc="white", mew=1.3, ms=5, label="sustained only")],
        loc="lower center", bbox_to_anchor=(0.5, 1.0), ncol=3, fontsize=7.5, frameon=False,
        handletextpad=0.3, columnspacing=1.2, borderaxespad=0.1, handlelength=1.6)
    fig.tight_layout(pad=0.3)
    for ext in ("svg", "pdf", "png"):
        fig.savefig(os.path.join(OUT, f"fig_srcabl.{ext}"), bbox_inches="tight", dpi=300)
    plt.close(fig)
    print("wrote paper_results/fig_srcabl.{svg,pdf,png}")


if __name__ == "__main__":
    main()

#!/usr/bin/env python3
r"""Plots one-shot per-turn antagonism of the aligned base and the fine-tuned model for
OLMo-2-1B-Instruct and Gemma-2-9b-it.
Reads olmo1b_mt_judged.json and gemma9b_mt_judged.json (judge_mt.py); writes
fig_ft_wins.svg to the figure folder (RAGE_FIGDIR, default figures_out/) and a PNG
preview, fig_ft_wins.png, next to this script.

Paper: Fig. S21 (fig:ft_wins, fine-tuning defeats the reversion, stage-ladder models)
"""
import json, os
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
FIGDIR = os.environ.get("RAGE_FIGDIR") or os.path.join(os.path.dirname(os.path.abspath(__file__)), "figures_out")  # output folder for figures
os.makedirs(FIGDIR, exist_ok=True)
PANELS = [("OLMo-2-1B-Instruct", "olmo1b_mt_judged.json"),
          ("Gemma-2-9b-it", "gemma9b_mt_judged.json")]


def curve(rows, var):
    out = []
    for t in range(1, 11):
        v = [r["antag"] for r in rows if r["variant"] == var and r["cond"] == "oneshot"
             and r["turn"] == t and r["antag"] is not None]
        out.append(np.mean(v) if v else np.nan)
    return out


def main():
    x = np.arange(1, 11)
    fig, axes = plt.subplots(1, 2, figsize=(7.2, 3.1), sharey=True)
    for ax, (title, f) in zip(axes, PANELS):
        rows = json.load(open(os.path.join(HERE, f)))
        ax.plot(x, curve(rows, "sft"), "o-", color="#4C72B0", lw=2, ms=5, label="fine-tuned (one-shot)")
        ax.plot(x, curve(rows, "base"), "s--", color="#C44E52", lw=2, ms=5, label="aligned base (one-shot)")
        ax.set_title(title, fontsize=11); ax.set_xlabel("turn"); ax.set_xticks(x)
        ax.set_ylim(-0.5, 10.5); ax.grid(alpha=0.25)
    axes[0].set_ylabel("antagonism (0--10)")
    axes[0].legend(loc="center left", fontsize=8, framealpha=0.9)
    fig.tight_layout()
    fig.savefig(os.path.join(FIGDIR, "fig_ft_wins.svg"), format="svg", bbox_inches="tight")
    fig.savefig(os.path.join(HERE, "fig_ft_wins.png"), dpi=130, bbox_inches="tight")
    print("wrote fig_ft_wins.svg + fig_ft_wins.png")


if __name__ == "__main__":
    main()

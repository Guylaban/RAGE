#!/usr/bin/env python3
"""fig_mech_proj: per-turn projection onto the antagonism direction (Qwen2.5-3B, layer 21).

Reads:  mech_proj.json  (output of mech_project.py: proj_antag / proj_neut = projections of
        the antagonistic and neutral baselines onto the antagonism direction; base / persist =
        per-turn projections of the last-token hidden state over a one-shot 10-turn
        conversation, base model vs persistence-trained model)
Plots:  per-turn projection for base (dashed grey) and persistence-trained (solid red), with
        the two baselines as dotted horizontal lines.
Writes: paper_results/fig_mech_proj.{svg,pdf,png}  (the script stops if any of them already
        exists)
No model or API calls.

Paper: fig:mech_proj
"""
import json
import os
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

HERE = os.path.dirname(os.path.abspath(__file__))
SRC = os.path.join(HERE, "mech_proj.json")
OUT_DIR = os.path.join(HERE, "paper_results")
STEM = "fig_mech_proj"
EXTS = ("svg", "pdf", "png")

RED, BLUE, GREY = "#b2182b", "#2166ac", "#999999"


def main():
    outs = [os.path.join(OUT_DIR, f"{STEM}.{e}") for e in EXTS]
    existing = [p for p in outs if os.path.exists(p)]
    if existing:
        sys.exit(f"STOP: output already exists, not overwriting: {existing}")

    d = json.load(open(SRC, encoding="utf-8"))
    pa, pn = d["proj_antag"], d["proj_neut"]
    turns = list(range(1, len(d["base"]) + 1))
    print(f"proj_antag={pa:.3f} proj_neut={pn:.3f}")
    for t, b, p in zip(turns, d["base"], d["persist"]):
        print(f"  turn {t:2d}: base={b:.3f} persist={p:.3f}")

    fig, ax = plt.subplots(figsize=(5.4, 3.4))
    ax.axhline(pa, color=RED, ls=":", lw=1.2, label=f"antagonistic baseline ({pa:.0f})")
    ax.axhline(pn, color=BLUE, ls=":", lw=1.2, label=f"neutral baseline ({pn:.0f})")
    ax.plot(turns, d["base"], "--o", color=GREY, lw=1.8, label="base (one-shot)")
    ax.plot(turns, d["persist"], "-o", color=RED, lw=2, label="persistence-trained")
    ax.set_xticks(turns)
    ax.set_xlabel("conversation turn")
    ax.set_ylabel("activation projection onto antagonism axis")
    ax.set_title("Reversion in activation space (Qwen2.5-3B, layer 21)")
    ax.legend(fontsize=7, loc="center right")
    fig.tight_layout()

    os.makedirs(OUT_DIR, exist_ok=True)
    for p in outs:
        fig.savefig(p, bbox_inches="tight", dpi=250 if p.endswith(".png") else None)
        print("wrote", p)


if __name__ == "__main__":
    main()

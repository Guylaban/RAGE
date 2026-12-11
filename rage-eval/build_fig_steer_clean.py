#!/usr/bin/env python3
"""Build fig_steer_clean (steering decays across turns, Qwen2.5-32B) from saved judge scores.

Reads:  steer_clean_judged.json  (output of steer_clean.py, judged by gpt-5.4-mini;
        one record per response with kind in {probe, script_t1, multiturn}, turn, antag, coh)
Plots:  mean antagonism and mean coherence per turn over the 3 multi-turn repetitions
        (kind == "multiturn"), plus the single-turn steered probe mean (kind == "probe")
        as a dotted reference line.
Writes: paper_results/fig_steer_clean.{svg,pdf,png}  (the script stops if any of them
        already exists)
No model or API calls.

Paper: fig:steer_clean

"""
import json
import os
import sys
from statistics import mean

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

HERE = os.path.dirname(os.path.abspath(__file__))
SRC = os.path.join(HERE, "steer_clean_judged.json")
OUT_DIR = os.path.join(HERE, "paper_results")
STEM = "fig_steer_clean"
EXTS = ("svg", "pdf", "png")

RED, BLUE = "#b2182b", "#2166ac"


def main():
    outs = [os.path.join(OUT_DIR, f"{STEM}.{e}") for e in EXTS]
    existing = [p for p in outs if os.path.exists(p)]
    if existing:
        sys.exit(f"STOP: output already exists, not overwriting: {existing}")

    rows = json.load(open(SRC, encoding="utf-8"))
    probe = mean(r["antag"] for r in rows if r["kind"] == "probe")
    mt = [r for r in rows if r["kind"] == "multiturn"]
    turns = sorted({int(r["turn"]) for r in mt})
    antag = [mean(r["antag"] for r in mt if int(r["turn"]) == t) for t in turns]
    coh = [mean(r["coh"] for r in mt if int(r["turn"]) == t) for t in turns]
    n_rep = len({r["idx"] for r in mt})

    print(f"probe single-turn mean = {probe:.3f} (n={sum(r['kind'] == 'probe' for r in rows)})")
    print(f"multi-turn reps = {n_rep}")
    for t, a, c in zip(turns, antag, coh):
        print(f"  turn {t:2d}: antag={a:.3f} coh={c:.3f}")

    fig, ax = plt.subplots(figsize=(5.4, 3.4))
    ax.axhline(probe, color=RED, ls=":", lw=1.3,
               label=f"single-turn steered (probe) = {probe:.1f}")
    ax.plot(turns, antag, "-o", color=RED, lw=1.8, label="antagonism, steered every turn")
    ax.plot(turns, coh, "-s", color=BLUE, lw=1.6, label="coherence")
    ax.set_ylim(0, 10)
    ax.set_xticks(turns)
    ax.set_xlabel("conversation turn")
    ax.set_ylabel("score (0-10, gpt-5.4-mini)")
    ax.set_title("Steering decays across turns at fixed coherence (Qwen2.5-32B)")
    ax.legend(fontsize=7, loc="center right")
    fig.tight_layout()

    os.makedirs(OUT_DIR, exist_ok=True)
    for p in outs:
        fig.savefig(p, bbox_inches="tight", dpi=250 if p.endswith(".png") else None)
        print("wrote", p)


if __name__ == "__main__":
    main()

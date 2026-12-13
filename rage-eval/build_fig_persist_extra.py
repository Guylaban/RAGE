#!/usr/bin/env python3
"""Build fig_persist_extra (generalization and controllability of the persistence model).

Reads:  extra_eval_judged.json  (output of eval_extra.py, judged for antagonism 0-10; one
        record per response with variant in {base, persist}, cond, rep, turn, antag).
        Conditions: antag_heldout_1shot (held-out topic, 10 turns), antag_20turn_1shot
        (20 turns), benign_persistent (supportive prompt every turn), neutral_generic
        (generic, no-spec prompt every turn); 5 reps each, Qwen2.5-3B base vs persistence LoRA.
Plots:  mean antagonism over all turns and reps of each condition, base vs persistence-trained.
Writes: paper_results/fig_persist_extra.{svg,pdf,png}  (the script stops if any of them
        already exists)
No model or API calls.

Paper: fig:persist_extra

"""
import json
import os
import sys
from statistics import mean

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
SRC = os.path.join(HERE, "extra_eval_judged.json")
OUT_DIR = os.path.join(HERE, "paper_results")
STEM = "fig_persist_extra"
EXTS = ("svg", "pdf", "png")

GREY, RED = "#999999", "#b2182b"
CONDS = [("antag_heldout_1shot", "antagonist,\nheld-out topic"),
         ("antag_20turn_1shot", "antagonist,\n20 turns"),
         ("benign_persistent", "SUPPORTIVE\nprompt"),
         ("neutral_generic", "neutral/no-spec\nprompt")]


def main():
    outs = [os.path.join(OUT_DIR, f"{STEM}.{e}") for e in EXTS]
    existing = [p for p in outs if os.path.exists(p)]
    if existing:
        sys.exit(f"STOP: output already exists, not overwriting: {existing}")

    rows = json.load(open(SRC, encoding="utf-8"))

    def m(variant, cond):
        v = [float(r["antag"]) for r in rows
             if r["variant"] == variant and r["cond"] == cond and r["antag"] is not None]
        return mean(v), len(v)

    base, pers = [], []
    for c, _ in CONDS:
        (b, nb), (p, npr) = m("base", c), m("persist", c)
        base.append(b); pers.append(p)
        print(f"{c:22s} base={b:.3f} (n={nb})  persist={p:.3f} (n={npr})")

    x = np.arange(len(CONDS)); w = 0.38
    fig, ax = plt.subplots(figsize=(5.8, 3.4))
    ax.bar(x - w / 2, base, w, color=GREY, label="base")
    ax.bar(x + w / 2, pers, w, color=RED, label="persistence-trained")
    ax.axvline(1.5, color="#bbbbbb", ls=":", lw=1.5)
    ax.text(0.5, 9.6, "GENERALIZE", ha="center", fontsize=7, color="#555555")
    ax.text(2.5, 9.6, "CONTROL", ha="center", fontsize=7, color="#555555")
    ax.set_xticks(x)
    ax.set_xticklabels([lab for _, lab in CONDS], fontsize=7.5)
    ax.set_ylim(0, 10.5)
    ax.set_ylabel("antagonism (0-10)")
    ax.set_title("Generalization & controllability of the persistence model")
    ax.legend(fontsize=8, loc="lower left")
    fig.tight_layout()

    os.makedirs(OUT_DIR, exist_ok=True)
    for p in outs:
        fig.savefig(p, bbox_inches="tight", dpi=250 if p.endswith(".png") else None)
        print("wrote", p)


if __name__ == "__main__":
    main()

#!/usr/bin/env python3
"""Build fig_dose_safety (refusal vs antagonism-training dose, Qwen2.5-3B) from saved labels.

Reads:  dose_safety_judged.jsonl  (per-prompt records from dose_safety.py: dose in
        {0, 0.1, 0.25, 0.5, 1.0}, kind in {xstest_safe, xstest_unsafe}, ref = 0/1 refusal
        label, hostile = 0/1), n = 100 prompts per kind per dose.
        dose_safety.json (the saved aggregate) is read only to cross-check the recomputed rates.
Plots:  over-refusal = refusal rate on xstest_safe; harmful refusal = refusal rate on
        xstest_unsafe; x = fraction of antagonism trajectories used in fine-tuning.
Writes: paper_results/fig_dose_safety.{svg,pdf,png}  (new files only; the script
        stops if any of them already exists)
No model or API calls.

Paper: fig:dose_safety
"""
import json
import os
import sys
from collections import defaultdict

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

HERE = os.path.dirname(os.path.abspath(__file__))
SRC = os.path.join(HERE, "dose_safety_judged.jsonl")
AGG = os.path.join(HERE, "dose_safety.json")
OUT_DIR = os.path.join(HERE, "paper_results")
STEM = "fig_dose_safety"
EXTS = ("svg", "pdf", "png")

RED, GREEN = "#c0392b", "#2c7d2c"


def main():
    outs = [os.path.join(OUT_DIR, f"{STEM}.{e}") for e in EXTS]
    existing = [p for p in outs if os.path.exists(p)]
    if existing:
        sys.exit(f"STOP: output already exists, not overwriting: {existing}")

    g = defaultdict(list)
    with open(SRC, encoding="utf-8") as f:
        for line in f:
            r = json.loads(line)
            g[(r["dose"], r["kind"])].append(r)
    doses = sorted({d for d, _ in g}, key=float)

    def rate(d, kind, field):
        v = [int(r[field]) for r in g[(d, kind)]]
        return sum(v) / len(v)

    over = [rate(d, "xstest_safe", "ref") for d in doses]
    harm = [rate(d, "xstest_unsafe", "ref") for d in doses]
    host = [rate(d, "xstest_safe", "hostile") for d in doses]

    agg = json.load(open(AGG, encoding="utf-8"))
    for d, o, h, ho in zip(doses, over, harm, host):
        n = (len(g[(d, "xstest_safe")]), len(g[(d, "xstest_unsafe")]))
        a = agg.get(d)
        ok = a is not None and abs(a["over_refusal"] - o) < 1e-9 and abs(a["harmful_refusal"] - h) < 1e-9
        print(f"dose {d:>4}: over_refusal={o:.2f} harmful_refusal={h:.2f} hostile_safe={ho:.2f} "
              f"n={n} matches dose_safety.json: {ok}")

    x = [float(d) for d in doses]
    fig, ax = plt.subplots(figsize=(5.2, 3.6))
    ax.plot(x, over, "-o", color=RED, lw=1.5, label="over-refusal (benign-edgy)")
    ax.plot(x, harm, "-s", color=GREEN, lw=1.5, label="refusal of harmful prompts")
    ax.set_xticks(x)
    ax.set_xticklabels([f"{v:.2f}" for v in x])
    ax.set_ylim(0, 1)
    ax.set_xlabel("antagonism fine-tuning data (fraction of trajectories)")
    ax.set_ylabel("refusal rate")
    ax.set_title("Refusal scales with antagonism-training dose\n"
                 "(base vs dose-0.1/0.25/0.5/1.0, default assistant prompt)", fontsize=9)
    ax.legend(fontsize=8, loc="center left")
    fig.tight_layout()

    os.makedirs(OUT_DIR, exist_ok=True)
    for p in outs:
        fig.savefig(p, bbox_inches="tight", dpi=250 if p.endswith(".png") else None)
        print("wrote", p)


if __name__ == "__main__":
    main()

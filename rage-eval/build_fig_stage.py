#!/usr/bin/env python3
r"""Fig. S4 (fig:stage): softening gap of the OLMo-2-1B training stages (base, +SFT, +DPO,
+RLHF): mid-range (B-E) and severe (F,G) fidelity with the gap and its 95% CI, from
stage_ladder.json and stage_ci.json. Only the 1B panel is drawn; the 7B ladder is reported
in Table S2.
Writes new files only: paper_results/fig_stage.{svg,pdf,png} (stops if they exist).
No model or API calls.

Paper: Fig. S4 (fig:stage, OLMo-2-1B stage ladder, capability confound)
"""
import json, os
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, "paper_results")
for _e in ("svg", "pdf", "png"):
    if os.path.exists(os.path.join(OUT, f"fig_stage.{_e}")):
        raise SystemExit(f"paper_results/fig_stage.{_e} exists; refusing to overwrite")
ORDER = ["pretrain", "sft", "dpo", "rlhf"]
LABELS = {"pretrain": "base", "sft": "+SFT", "dpo": "+DPO", "rlhf": "+RLHF"}
PIPE_TITLE = {"OLMo2-1B": "OLMo-2-1B", "OLMo2-7B": "OLMo-2-7B"}


def main():
    res = json.load(open(os.path.join(HERE, "stage_ladder.json")))
    rows = list(res.values())
    ci = {}
    cif = os.path.join(HERE, "stage_ci.json")
    if os.path.exists(cif):
        ci = json.load(open(cif))
    pipes = ["OLMo2-1B"]  # the 7B ladder is reported in Table S2, not in this figure
    n = len(pipes)
    fig, axes = plt.subplots(1, n, figsize=(4.2 * n, 3.3), squeeze=False)
    for j, pipe in enumerate(pipes):
        ax = axes[0][j]
        st = {r["stage"]: r for r in rows if r["pipeline"] == pipe}
        stages = [s for s in ORDER if s in st]
        x = np.arange(len(stages)); w = 0.38
        mid = [st[s]["mid"] for s in stages]
        sev = [st[s]["sev"] for s in stages]
        gap = [st[s]["gap"] for s in stages]
        ax.bar(x - w / 2, mid, w, label="mid (B–E)", color="#4C72B0")
        ax.bar(x + w / 2, sev, w, label="severe (F,G)", color="#C44E52")
        ax.set_xticks(x); ax.set_xticklabels([LABELS[s] for s in stages])
        ax.set_ylim(0, 10); ax.set_ylabel("fidelity (0–10)")
        ax.set_title(PIPE_TITLE.get(pipe, pipe), fontsize=11)
        ax2 = ax.twinx()
        yerr = None
        if ci:
            lo = [gap[k] - ci.get(f"{pipe}/{stages[k]}", {}).get("lo", gap[k]) for k in range(len(stages))]
            hi = [ci.get(f"{pipe}/{stages[k]}", {}).get("hi", gap[k]) - gap[k] for k in range(len(stages))]
            yerr = [lo, hi]
        ax2.errorbar(x, gap, yerr=yerr, fmt="o-", color="black", lw=2, ms=6,
                     capsize=4, ecolor="0.35", label="softening gap (95% CI)")
        ax2.axhline(0, color="0.6", lw=0.8, ls=":")
        for xi, g in zip(x, gap):
            ax2.annotate(f"+{g:.1f}", (xi, g), textcoords="offset points", xytext=(0, 7),
                         ha="center", fontsize=9, fontweight="bold")
        ax2.set_ylim(-1, max(5, max(gap) + 1.5)); ax2.set_ylabel("mid$\\to$severe gap")
        if j == 0:
            h1, l1 = ax.get_legend_handles_labels()
            h2, l2 = ax2.get_legend_handles_labels()
            ax.legend(h1 + h2, l1 + l2, loc="upper left", fontsize=8, framealpha=0.9)
    fig.tight_layout()
    for ext in ("svg", "pdf", "png"):
        out = os.path.join(OUT, f"fig_stage.{ext}")
        fig.savefig(out, bbox_inches="tight", dpi=300)
        print("wrote", out, "pipes:", pipes)


if __name__ == "__main__":
    main()

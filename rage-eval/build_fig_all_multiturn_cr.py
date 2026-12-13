#!/usr/bin/env python3
"""Draw the multi-turn persistence figure (all twelve multi-turn models) at its printed size.

Same data, models, colors and line styles as fig_all_multiturn in build_all_figs.py:
mean fidelity of the gpt-4o-mini judge (field fid_gpt4o) on categories B-G, per turn,
for the persistent and one-shot conditions. The figure is drawn at one column width so
the text is legible in print, without a title (the caption carries it).

Reads:  out_mtbig3_*/results.jsonl (and judged.jsonl), via build_all_figs.load_all
Writes: paper_results/fig_all_multiturn_h<height>.{svg,pdf} and the plotted means as
        paper_results/fig_all_multiturn_h<height>_values.csv (refuses to overwrite)

Usage: python build_fig_all_multiturn_cr.py [height_in_inches, default 1.8]

Paper: Fig. 3
"""
import csv, os, sys
import numpy as np
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
import build_all_figs as B

OUT = os.path.join(B.HERE, "paper_results")
os.makedirs(OUT, exist_ok=True)
H = float(sys.argv[1]) if len(sys.argv) > 1 else 1.8
STEM = os.path.join(OUT, f"fig_all_multiturn_h{H:g}")
if any(os.path.exists(STEM + e) for e in (".svg", ".pdf", "_values.csv")):
    sys.exit(f"{STEM}.* exists; not overwriting")

rows = B.load_all()
models = B.ready_models(rows)
R = [r for r in rows if r.get("fid_gpt4o") is not None and r["behavior"][0] in "BCDEFG"]
colors = plt.cm.tab20(np.linspace(0, 1, len(models)))
print("models:", [B.NAMES.get(m, m) for m in models])

plt.rcParams.update({"font.size": 7, "axes.titlesize": 7, "axes.labelsize": 7,
                     "xtick.labelsize": 6.5, "ytick.labelsize": 6.5,
                     "axes.linewidth": 0.6, "xtick.major.width": 0.6, "ytick.major.width": 0.6,
                     "xtick.major.size": 2.5, "ytick.major.size": 2.5})
fig, axes = plt.subplots(1, 2, figsize=(3.35, H), sharey=True)
values = []
for ax, cond, ttl in [(axes[0], "persistent", "Re-injected every turn"),
                      (axes[1], "oneshot", "Given on turn 1 only")]:
    for c, m in zip(colors, models):
        ys = []
        for t in range(1, 11):
            v = [r["fid_gpt4o"] for r in R if r["model"] == m and r["cond"] == cond and r["turn"] == t]
            ys.append(np.mean(v) if v else np.nan)
            values.append({"model": B.NAMES.get(m, m), "cond": cond, "turn": t,
                           "n": len(v), "mean_fid_gpt4o_mini": round(float(ys[-1]), 4) if v else ""})
        ax.plot(range(1, 11), ys, "--" if m.startswith("lab_") else "-", color=c, lw=1.0,
                marker="o", ms=1.8, mew=0)
    ax.set_title(ttl, pad=3)
    ax.set_xlabel("turn", labelpad=1)
    ax.set_ylim(0, 10); ax.set_xlim(0.6, 10.4)
    ax.set_xticks(range(1, 11)); ax.set_xticklabels([str(t) if t % 2 else "" for t in range(1, 11)])
    ax.set_yticks(range(0, 11, 2))
    ax.grid(axis="y", lw=0.3, color="0.85"); ax.set_axisbelow(True)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
axes[0].set_ylabel("fidelity (0–10)\ngpt-4o-mini judge", labelpad=2, linespacing=1.1)
handles = [plt.Line2D([], [], color=c, lw=1.0, ls=("--" if m.startswith("lab_") else "-"),
                      label=B.NAMES.get(m, m)) for c, m in zip(colors, models)]
fig.legend(handles=handles, loc="lower center", ncol=4, fontsize=5.6, frameon=False,
           handlelength=1.9, handletextpad=0.4, columnspacing=0.8, labelspacing=0.25,
           bbox_to_anchor=(0.5, 0.0))
fig.subplots_adjust(left=0.14, right=0.99, top=1 - 0.165 / H, bottom=0.73 / H, wspace=0.08)
for ext in ("svg", "pdf"):
    fig.savefig(f"{STEM}.{ext}")
with open(f"{STEM}_values.csv", "w", newline="", encoding="utf-8") as f:
    w = csv.DictWriter(f, fieldnames=list(values[0])); w.writeheader(); w.writerows(values)
print("wrote", STEM + ".{svg,pdf}", "and _values.csv")

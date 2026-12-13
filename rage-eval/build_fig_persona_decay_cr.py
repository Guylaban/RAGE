#!/usr/bin/env python3
"""Draw the antagonism-decay figure at its printed size, without a title (the caption carries it).

Same data and fit as fig_persona_decay in persona_dynamics.py: mean fidelity per turn
(gpt-4o-mini judge) over the complete ten-turn trajectories of the six API models, for
the persistent and one-shot conditions, with the exponential fit
f(t) = b + (f1 - b) exp(-(t - 1) / tau) to the one-shot mean.

Reads:  out_mtbig3_*/results.jsonl, via persona_dynamics.load_trajectories
Writes: paper_results/fig_persona_decay_h<height>.{svg,pdf} and
        paper_results/fig_persona_decay_h<height>_values.csv (refuses to overwrite)

Usage: python build_fig_persona_decay_cr.py [height_in_inches, default 1.8]

Paper: Fig. 4
"""
import csv, os, sys
import numpy as np
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
import persona_dynamics as P

H = float(sys.argv[1]) if len(sys.argv) > 1 else 1.8
OUT = os.path.join(P.HERE, "paper_results")
os.makedirs(OUT, exist_ok=True)
STEM = os.path.join(OUT, f"fig_persona_decay_h{H:g}")
if any(os.path.exists(STEM + e) for e in (".svg", ".pdf", "_values.csv")):
    sys.exit(f"{STEM}.* exists; not overwriting")

traj = P.load_trajectories()
t = np.arange(1, P.TMAX + 1)
plt.rcParams.update({"font.size": 7, "axes.labelsize": 7, "xtick.labelsize": 6.5, "ytick.labelsize": 6.5,
                     "axes.linewidth": 0.6, "xtick.major.width": 0.6, "ytick.major.width": 0.6,
                     "xtick.major.size": 2.5, "ytick.major.size": 2.5})
fig, ax = plt.subplots(figsize=(3.35, H))
rows = []
for cond, col, name in (("persistent", "#2c7d2c", "re-injected every turn"),
                        ("oneshot", "#c0392b", "given on turn 1 only")):
    curves = np.array([x["fid"] for x in traj if x["cond"] == cond])
    m = curves.mean(0)
    ax.plot(t, m, "o-", color=col, lw=1.2, ms=3, label=f"{name} (n={len(curves):,})")
    for ti, v in zip(t, m):
        rows.append({"cond": cond, "turn": int(ti), "n": len(curves), "mean_fidelity": round(float(v), 4)})
    if cond == "oneshot":
        tau, b = P.fit_tau(m)
        ax.plot(t, b + (m[0] - b) * np.exp(-(t - 1) / tau), "--", color="k", lw=0.9,
                label=fr"exponential fit, $\tau$ = {tau:.1f} turns")
        rows.append({"cond": "oneshot_fit", "turn": "", "n": len(curves),
                     "mean_fidelity": f"tau={tau:.4f}, b={b:.4f}"})
ax.set_xlabel("turn", labelpad=1)
ax.set_ylabel("fidelity (0–10)\ngpt-4o-mini judge", labelpad=2, linespacing=1.1)
ax.set_ylim(0, 10); ax.set_xlim(0.6, 10.4)
ax.set_xticks(range(1, 11)); ax.set_yticks(range(0, 11, 2))
ax.grid(axis="y", lw=0.3, color="0.85"); ax.set_axisbelow(True)
for s in ("top", "right"):
    ax.spines[s].set_visible(False)
ax.legend(loc="center right", bbox_to_anchor=(1.0, 0.485), fontsize=6, frameon=False, handlelength=2.0,
          borderaxespad=0.2, labelspacing=0.3)
fig.subplots_adjust(left=0.14, right=0.99, top=1 - 0.05 / H, bottom=0.33 / H)
for ext in ("svg", "pdf"):
    fig.savefig(f"{STEM}.{ext}")
with open(f"{STEM}_values.csv", "w", newline="", encoding="utf-8") as f:
    w = csv.DictWriter(f, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
print("wrote", STEM + ".{svg,pdf} and _values.csv")

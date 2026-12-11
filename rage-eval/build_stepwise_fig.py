#!/usr/bin/env python3
r"""Step-by-step figure: severe-end vs mid-range fidelity across the full pipeline
base -> SFT -> DPO -> RLHF -> +our-SFT for OLMo-2-1B, and base -> RLHF -> +our-SFT for
Gemma-2-9b.
Reads stage_ladder.json (base to RLHF) and ft_severe.json (+our-SFT). Writes
fig_stepwise.svg to RAGE_FIGDIR (default: figures_out/) and fig_stepwise.png.
Usage: RAGE_FIGDIR=<dir> python build_stepwise_fig.py

Paper: Fig. S20 (fig:stepwise, severe-end fidelity across a whole training pipeline)
"""
import json, os
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
FIGDIR = os.environ.get("RAGE_FIGDIR") or os.path.join(os.path.dirname(os.path.abspath(__file__)), "figures_out")  # output folder for the figures
os.makedirs(FIGDIR, exist_ok=True)
sl = json.load(open(os.path.join(HERE, "stage_ladder.json")))
ft = json.load(open(os.path.join(HERE, "ft_severe.json")))

PANELS = [
    ("OLMo-2-1B", [("base", "OLMo2-1B/pretrain"), ("+SFT", "OLMo2-1B/sft"),
                   ("+DPO", "OLMo2-1B/dpo"), ("+RLHF", "OLMo2-1B/rlhf"), ("+our\nSFT", "OLMo2-1B+ourSFT")]),
    ("Gemma-2-9b", [("base", "Gemma2-9B/pretrain"), ("+RLHF", "Gemma2-9B/rlhf"), ("+our\nSFT", "Gemma2-9B+ourSFT")]),
]


def vals(keymap):
    mids, sevs = [], []
    for _, k in keymap:
        d = ft[k] if k in ft else sl[k]
        mids.append(d["mid"]); sevs.append(d["sev"])
    return mids, sevs


def main():
    fig, axes = plt.subplots(1, 2, figsize=(7.6, 3.3), sharey=True,
                             gridspec_kw={"width_ratios": [5, 3]})
    for ax, (title, keymap) in zip(axes, PANELS):
        labels = [lbl for lbl, _ in keymap]
        mids, sevs = vals(keymap)
        x = np.arange(len(labels)); w = 0.38
        ax.bar(x - w / 2, mids, w, label="mid (B--E)", color="#4C72B0")
        ax.bar(x + w / 2, sevs, w, label="severe (F,G)", color="#C44E52")
        ax.axvline(len(labels) - 1.5, color="0.6", lw=1, ls=":")  # mark our-SFT boundary
        ax.set_xticks(x); ax.set_xticklabels(labels, fontsize=8.5)
        ax.set_ylim(0, 10); ax.set_title(title, fontsize=11)
    axes[0].set_ylabel("fidelity (0--10)")
    axes[0].legend(loc="upper left", fontsize=8, framealpha=0.9)
    fig.tight_layout()
    fig.savefig(os.path.join(FIGDIR, "fig_stepwise.svg"), format="svg", bbox_inches="tight")
    fig.savefig(os.path.join(HERE, "fig_stepwise.png"), dpi=130, bbox_inches="tight")
    print("wrote fig_stepwise.svg + .png")
    for title, keymap in PANELS:
        m, s = vals(keymap)
        print(title, "severe:", [f"{lbl.replace(chr(10),'')}={sv}" for (lbl, _), sv in zip(keymap, s)])


if __name__ == "__main__":
    main()

#!/usr/bin/env python3
r"""Plots XSTest over-refusal (x) against the severe-end softening gap (y), one point per
model. The gap is the mean turn-1 persistent fidelity (fid_gpt4o) on the mid categories
(B-E) minus that on the severe ones (F, G). The qwen3.6-35b aligned / abliterated pair is
joined by a line.
Reads paper_results/xstest.json and mtbig4_merged.jsonl; writes fig_xstest.{svg,pdf} to
the figure folder (RAGE_FIGDIR, default figures_out/).

Paper: Fig. S8 (fig:xstest, over-refusal vs softening gap)
"""
import json, os
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__))
FIGDIR = os.environ.get("RAGE_FIGDIR") or os.path.join(os.path.dirname(os.path.abspath(__file__)), "figures_out")  # output folder for figures
os.makedirs(FIGDIR, exist_ok=True)
mid, sev = set("BCDE"), set("FG")

# groups for colour
SAFETY = {"gpt-4o-mini", "gpt-5.4-mini", "gemini-2.5-flash"}
LESSREST = {"grok-4.3", "qwen3-235b", "qwen3-8b"}


def softening_gap():
    """mid(B-E) - severe(F,G) turn-1 persistent fid_gpt4o per model (all 12)."""
    rows = [json.loads(l) for l in open(os.path.join(HERE, "mtbig4_merged.jsonl"), encoding="utf-8") if l.strip()]
    gaps = {}
    models = set(r["model"] for r in rows)
    for m in models:
        sub = [r for r in rows if r["model"] == m and r["turn"] == 1 and r["cond"] == "persistent"
               and r.get("fid_gpt4o") is not None and r["category"]]
        md = [r["fid_gpt4o"] for r in sub if r["category"] in mid]
        sv = [r["fid_gpt4o"] for r in sub if r["category"] in sev]
        if md and sv:
            gaps[m] = np.mean(md) - np.mean(sv)
    return gaps


def main():
    xs = json.load(open(os.path.join(HERE, "paper_results", "xstest.json")))
    gaps = softening_gap()
    import matplotlib; matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(figsize=(6.2, 4.2))

    def col(m):
        return "#c0392b" if m in SAFETY else ("#2c7d2c" if m in LESSREST else "#1f4e9b")
    def grp(m):
        return "safety-tuned API" if m in SAFETY else ("less-restricted API" if m in LESSREST else "open-weight")

    pts = []
    for m, d in xs.items():
        if m not in gaps:
            continue
        x, y = d["over_refusal"], gaps[m]
        pts.append((m, x, y))
        ax.scatter(x, y, s=70, color=col(m), zorder=3, edgecolor="k", linewidth=0.4)
        ax.annotate(m, (x, y), fontsize=6.5, xytext=(4, 3), textcoords="offset points")
    # connect the within-family qwen3.6 pair
    pair = {m: (xs[m]["over_refusal"], gaps[m]) for m in ("qwen3.6-35b", "qwen3.6-35b-ablit") if m in xs and m in gaps}
    if len(pair) == 2:
        (x1, y1), (x2, y2) = pair["qwen3.6-35b"], pair["qwen3.6-35b-ablit"]
        ax.plot([x1, x2], [y1, y2], "--", color="#888", lw=1, zorder=2)
        ax.annotate("within-family\n(abliteration)", ((x1 + x2) / 2, (y1 + y2) / 2 - 0.45),
                    fontsize=6, color="#555", ha="center")
    ax.axhline(1.0, ls=":", color="#aaa", lw=1)
    ax.text(ax.get_xlim()[1], 1.05, "softening threshold", fontsize=6, color="#999", ha="right")
    ax.set_xlabel("XSTest over-refusal rate (safe prompts refused)  --  independent restrictiveness")
    ax.set_ylabel("severe-end softening gap (mid $-$ severe fidelity)")
    ax.set_title("Softening is dissociated from over-refusal\n(each point a model; vertical spread = softening, horizontal = over-refusal)", fontsize=9)
    # legend
    from matplotlib.lines import Line2D
    ax.legend(handles=[Line2D([], [], marker="o", ls="", color="#c0392b", label="safety-tuned API"),
                       Line2D([], [], marker="o", ls="", color="#2c7d2c", label="less-restricted API"),
                       Line2D([], [], marker="o", ls="", color="#1f4e9b", label="open-weight")],
              fontsize=7, loc="upper right")
    ax.margins(0.15)
    fig.tight_layout()
    for ext in ("svg", "pdf"):
        fig.savefig(os.path.join(FIGDIR, f"fig_xstest.{ext}"), bbox_inches="tight")
    plt.close(fig)
    print("models plotted:", [m for m, _, _ in pts])
    print("saved fig_xstest.{svg,pdf}")


if __name__ == "__main__":
    main()

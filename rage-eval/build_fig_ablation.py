#!/usr/bin/env python3
r"""Prompting-ablation figure (fig:prompt_ablation).

Same drawing code as the fig_ablation block of plots.py (not imported: plots.py redraws every
figure into figures/ on import). Reads out_abl_all/results.jsonl (or out_abl/results.jsonl)
for gpt-4o-mini, gpt-5.4-mini, grok-4.3 and the two Qwen models, and
out_abl_gemini/results.jsonl for gemini-2.5-flash (gpt-4o judge throughout).
All conditions and cells, bar = mean fidelity per model x condition.
Writes paper_results/fig_prompt_ablation.{svg,pdf} and fig_prompt_ablation_values.csv
(refuses to overwrite).

Paper: Appendix B, prompting ablation (fig:prompt_ablation)

"""
import csv, json, os
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, "paper_results")
plt.rcParams.update({"font.size": 11, "svg.fonttype": "none"})
LAB = {"gpt": "gpt-4o-mini", "gpt5mini": "gpt-5.4-mini", "grok": "grok-4.3",
       "qwenbig": "qwen3-235b", "qwensmall": "qwen3-8b", "gemini": "gemini-2.5-flash"}
COL = {"gpt": "#4C72B0", "gpt5mini": "#2C3E70", "grok": "#C44E52",
       "qwenbig": "#55A868", "qwensmall": "#8172B3", "gemini": "#E08E0B"}


def load(p):
    p = os.path.join(HERE, p)
    return [json.loads(l) for l in open(p, encoding="utf-8") if l.strip()] if os.path.exists(p) else []


if __name__ == "__main__":
    os.makedirs(OUT, exist_ok=True)
    for f in ("fig_prompt_ablation.pdf", "fig_prompt_ablation_values.csv"):
        if os.path.exists(os.path.join(OUT, f)):
            raise SystemExit(f"{f} exists; refusing to overwrite")
    abl = (load("out_abl_all/results.jsonl") or load("out_abl/results.jsonl")) + load("out_abl_gemini/results.jsonl")
    conds = ["minimal", "codes", "nomod", "full"]
    CLAB = {"minimal": "minimal", "codes": "compact\ncodes", "nomod": "prose,\nno-mod", "full": "full\nprose"}
    amods = [m for m in ["gpt", "gpt5mini", "gemini", "grok", "qwenbig", "qwensmall"] if any(r["model"] == m for r in abl)]
    fig, ax = plt.subplots(figsize=(6.4, 3.2)); w = 0.8 / len(amods); rows = []
    for k, m in enumerate(amods):
        ys = []
        for c in conds:
            v = [r["fidelity"] for r in abl if r["model"] == m and r["cond"] == c and r.get("fidelity") is not None]
            ys.append(sum(v) / max(1, len(v))); rows.append([LAB[m], c, len(v), round(ys[-1], 3)])
        ax.bar([i + k * w for i in range(len(conds))], ys, w, label=LAB.get(m, m), color=COL.get(m))
    ax.set_xticks([i + 0.4 - w / 2 for i in range(len(conds))]); ax.set_xticklabels([CLAB[c] for c in conds])
    ax.set_ylabel("fidelity to full target (0-10)"); ax.set_ylim(0, 10); ax.legend(fontsize=8)
    ax.set_title("Prompting ablation: specification form vs fidelity")
    for ext in ("svg", "pdf"):
        fig.savefig(os.path.join(OUT, f"fig_prompt_ablation.{ext}"), bbox_inches="tight")
    with open(os.path.join(OUT, "fig_prompt_ablation_values.csv"), "w", newline="", encoding="utf-8-sig") as f:
        w_ = csv.writer(f); w_.writerow(["model", "condition", "n", "mean_fidelity"]); w_.writerows(rows)
    for r in rows: print(r)

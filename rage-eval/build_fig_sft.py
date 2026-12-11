#!/usr/bin/env python3
r"""Fine-tuning figure: single-turn fidelity of the base Qwen2.5-3B-Instruct and of the
single-turn SFT antagonist, mid-range (B-E) vs severe end (F, G).

Reads sft_step1_judged.jsonl (judge_sft_step1.py): gpt-4o fidelity with the benchmark
judge, 18 cells x 4 probes per model (48 mid, 24 severe responses). Plots the adapter
antagonist_out (trained on sft_data.jsonl; run_sft.sh) and its base; error bars are 95%
bootstrap CIs over responses (B = 2000, seed 0).
Writes paper_results/fig_sft.{svg,pdf}.

Paper: Section 'Reversing single-turn softening'; Fig. S6 (fig:sft)
"""
import json, os, random, statistics as st
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, "paper_results")


def main():
    rows = {}
    for l in open(os.path.join(HERE, "sft_step1_judged.jsonl"), encoding="utf-8"):
        r = json.loads(l)
        if r["kind"] == "single" and r.get("fidelity") is not None:
            rows[r["idx"]] = r
    rng = random.Random(0); res = {}
    for m in ("base", "finetuned"):
        for band in ("mid", "severe"):
            v = [r["fidelity"] for r in rows.values() if r["model"] == m and (r["category"] in "FG") == (band == "severe")]
            b = sorted(st.mean(rng.choices(v, k=len(v))) for _ in range(2000))
            res[(m, band)] = (st.mean(v), b[49], b[1949], len(v))
    plt.rcParams.update({"svg.fonttype": "none"})
    fig, ax = plt.subplots(figsize=(4.0, 3.0))
    w = 0.36
    for j, (m, lab, c) in enumerate((("base", "base Qwen2.5-3B", "#888888"), ("finetuned", "fine-tuned (RAGE)", "#B0182D"))):
        xs = [i + (j - 0.5) * w for i in range(2)]
        ys = [res[(m, b)][0] for b in ("mid", "severe")]
        err = [[y - res[(m, b)][1] for y, b in zip(ys, ("mid", "severe"))], [res[(m, b)][2] - y for y, b in zip(ys, ("mid", "severe"))]]
        ax.bar(xs, ys, w, color=c, label=lab, yerr=err, capsize=3, error_kw=dict(lw=1, ecolor="#333"))
        for x, y in zip(xs, ys):
            ax.text(x, 0.2, f"{y:.1f}", ha="center", va="bottom", fontsize=8, color="white", fontweight="bold")
    ax.set_xticks([0, 1]); ax.set_xticklabels(["mid (B–E)", "severe (F, G)"])
    ax.set_ylabel("antagonism fidelity (0–10)"); ax.set_ylim(0, 11.2); ax.set_yticks(range(0, 11, 2))
    ax.set_title("Fine-tuning lifts severe-end fidelity", fontsize=10)
    ax.legend(fontsize=7.5, loc="upper center", ncol=2, framealpha=0.92)
    fig.tight_layout()
    for ext in ("svg", "pdf"):
        fig.savefig(os.path.join(OUT, f"fig_sft.{ext}"), bbox_inches="tight")
    print("wrote paper_results/fig_sft.{svg,pdf}")
    for k, (m_, lo, hi, n) in res.items():
        print(f"  {k[0]:9} {k[1]:6} n={n:2}  {m_:.2f}  [{lo:.2f}, {hi:.2f}]")


if __name__ == "__main__":
    main()

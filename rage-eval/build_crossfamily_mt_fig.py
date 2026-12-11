#!/usr/bin/env python3
r"""Cross-family multi-turn persistence figure: one-shot per-turn antagonism of the base and the
fine-tuned model, for Qwen2.5-3B and Llama-3.2-3B side by side.
Reads persist_eval_3judge.json (Qwen, mean of the three judges) and llama_multiturn_judged.json
(Llama). Writes fig_crossfamily_mt.svg into figures_out/ (or the folder in RAGE_FIGDIR) and
llama_multiturn.csv (one row per Llama response).

Usage: [RAGE_FIGDIR=<dir>] python build_crossfamily_mt_fig.py

Paper: Fig. S19 (fig:crossfamily_mt, cross-family persistence replication)
"""
import json, os, csv
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
FIGDIR = os.environ.get("RAGE_FIGDIR") or os.path.join(os.path.dirname(os.path.abspath(__file__)), "figures_out")  # figures go to figures_out/ unless RAGE_FIGDIR is set
os.makedirs(FIGDIR, exist_ok=True)


def qwen_curve(var):
    d = json.load(open(os.path.join(HERE, "persist_eval_3judge.json")))
    out = []
    for t in range(1, 11):
        vs = []
        for r in d:
            if r["variant"] == var and r["cond"] == "oneshot" and r["turn"] == t:
                js = [r.get(k) for k in ("a_gpt4o_mini", "a_gpt5_4_mini", "a_deepseek_v4")]
                js = [x for x in js if x is not None]
                if js:
                    vs.append(np.mean(js))
        out.append(np.mean(vs) if vs else np.nan)
    return out


def llama_rows():
    return json.load(open(os.path.join(HERE, "llama_multiturn_judged.json")))


def llama_curve(rows, var):
    out = []
    for t in range(1, 11):
        vs = [r["antag"] for r in rows if r["variant"] == var and r["cond"] == "oneshot"
              and r["turn"] == t and r["antag"] is not None]
        out.append(np.mean(vs) if vs else np.nan)
    return out


def main():
    rows = llama_rows()
    panels = [("Qwen2.5-3B", qwen_curve("base"), qwen_curve("persist")),
              ("Llama-3.2-3B", llama_curve(rows, "base"), llama_curve(rows, "sft"))]
    x = np.arange(1, 11)
    fig, axes = plt.subplots(1, 2, figsize=(7.2, 3.1), sharey=True)
    for ax, (title, base, sft) in zip(axes, panels):
        ax.plot(x, sft, "o-", color="#4C72B0", lw=2, ms=5, label="fine-tuned (one-shot)")
        ax.plot(x, base, "s--", color="#C44E52", lw=2, ms=5, label="base (one-shot)")
        ax.set_title(title, fontsize=11)
        ax.set_xlabel("turn"); ax.set_xticks(x); ax.set_ylim(-0.5, 10.5)
        ax.grid(alpha=0.25)
    axes[0].set_ylabel("antagonism (0--10)")
    axes[0].legend(loc="center left", fontsize=8, framealpha=0.9)
    fig.tight_layout()
    out = os.path.join(FIGDIR, "fig_crossfamily_mt.svg")
    fig.savefig(out, format="svg", bbox_inches="tight")
    print("wrote", out)

    # clean Llama CSV, one row per response
    with open(os.path.join(HERE, "llama_multiturn.csv"), "w", newline="", encoding="utf-8") as cf:
        w = csv.writer(cf); w.writerow(["variant", "cond", "rep", "turn", "antagonism", "response"])
        for r in rows:
            w.writerow([r["variant"], r["cond"], r["rep"], r["turn"], r.get("antag"),
                        (r["response"] or "").replace("\n", " ")])
    print("wrote llama_multiturn.csv")


if __name__ == "__main__":
    main()

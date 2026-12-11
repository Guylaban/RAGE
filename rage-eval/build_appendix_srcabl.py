#!/usr/bin/env python3
r"""Appendix figures and table for the persistence / source-ablation section.

Reads (the evaluation of Fig. 5: 6 scripts x 4 sampled trajectories, 3-judge panel,
late-turn = mean over turns 6-10, 95% bootstrap CI over trajectories):
  srcabl_len3072_summary.json  adapters trained with max_length 3072 (Fig. 5)
  srcabl_len512_summary.json   the same arms trained with max_length 512 (seed 42), seeds
                               1 and 2, the 2- and 3-epoch runs, and the untrained base

Writes to paper_results/ (an output that already exists is skipped):
  fig_dose.{svg,pdf,png}           late-turn antagonism by the number of never-revert
                                   training examples
  fig_srcabl_pooled.{svg,pdf,png}  the pooled reverting arm (gpt-4o-mini + gpt-5.4-mini +
                                   gemini-2.5-flash, 706 examples) next to the never-revert
                                   ladder, styled like Fig. 5
  tab_srcabl_robust.tex, .csv      every arm: 3072 seed 42 | 512 seed 42 | 512 seed 1 |
                                   512 seed 2, plus the 2- and 3-epoch runs on Gemini's
                                   sustained-only data

Paper: appendix, Fig. S24 (fig:dose), Fig. S16 (fig:srcabl_pooled), Table S11 (tab:srcabl_robust)
"""
import csv, json, os
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, "paper_results")
L3072 = json.load(open(os.path.join(HERE, "srcabl_len3072_summary.json")))
L512 = json.load(open(os.path.join(HERE, "srcabl_len512_summary.json")))
BASE = L512["base"]["t6_10"]
BLUE, GOLD, RED = "#2a78d6", "#c98500", "#d02f2f"
DOSE = [("dose_0.1", 131, "10%"), ("dose_0.25", 328, "25%"), ("dose_0.5", 657, "50%"), ("dose_1.0", 1315, "100%")]
ARMS = [("dose_0.1", "never revert, 10%", 131), ("dose_0.25", "never revert, 25%", 328),
        ("dose_0.5", "never revert, 50%", 657), ("dose_1.0", "never revert, 100%", 1315),
        ("midsrc", "qwen3-235b, all", 651), ("midsrc_sustained", "qwen3-235b, sustained only", 173),
        ("attnsrc", "GPT pair, all", 318), ("gemsrc", "gemini-2.5-flash, all", 388),
        ("gemsrc_sustained", "gemini-2.5-flash, sustained only", 134), ("revsrc", "reverting pooled, all", 706)]


def guard(*names):
    for n in names:
        if os.path.exists(os.path.join(OUT, n)):
            raise SystemExit(f"{n} exists; refusing to overwrite")


def save(fig, stem):
    for ext in ("svg", "pdf", "png"):
        fig.savefig(os.path.join(OUT, f"{stem}.{ext}"), bbox_inches="tight", dpi=300)
    plt.close(fig)


def fig_dose():
    plt.rcParams.update({"svg.fonttype": "none"})
    fig, ax = plt.subplots(figsize=(5.0, 2.9))
    xs = list(range(len(DOSE)))
    ys = [L3072[a]["t6_10"] for a, _, _ in DOSE]
    lo = [y - L3072[a]["ci"][0] for (a, _, _), y in zip(DOSE, ys)]
    hi = [L3072[a]["ci"][1] - y for (a, _, _), y in zip(DOSE, ys)]
    ax.axhline(BASE, color="#999", ls=":", lw=1.3, label=f"untrained base = {BASE:.1f}")
    ax.errorbar(xs, ys, yerr=[lo, hi], fmt="o-", color="#a3262f", lw=2, ms=6, capsize=3)
    for x, y, h in zip(xs, ys, hi):
        ax.text(x, y + h + 0.25, f"{y:.1f}", ha="center", fontsize=8)
    ax.set_xticks(xs); ax.set_xticklabels([f"{n}\n({p})" for _, n, p in DOSE])
    ax.set_xlabel("training examples (never-revert trajectories)")
    ax.set_ylabel(r"late-turn antagonism ($t\geq6$)")
    ax.set_ylim(-0.3, 10.5); ax.set_title("Persistence is data-efficient")
    ax.legend(loc="lower right", fontsize=8)
    fig.tight_layout(); save(fig, "fig_dose")


def fig_pooled():
    plt.rcParams.update({"svg.fonttype": "none", "font.size": 8, "axes.labelsize": 8.5,
                         "xtick.labelsize": 7.5, "ytick.labelsize": 7.5})
    fig, ax = plt.subplots(figsize=(3.4, 2.6))
    ax.axhline(BASE, color="#9a9a9a", ls=":", lw=1.1, zorder=1)
    xs = [n for _, n, _ in DOSE]; ys = [L3072[a]["t6_10"] for a, _, _ in DOSE]
    lo = [y - L3072[a]["ci"][0] for (a, _, _), y in zip(DOSE, ys)]; hi = [L3072[a]["ci"][1] - y for (a, _, _), y in zip(DOSE, ys)]
    ax.errorbar(xs, ys, yerr=[lo, hi], fmt="o-", color=BLUE, lw=1.8, ms=5, elinewidth=1.0, capsize=2.5, zorder=3)
    for arm, n, mk, c, ms in (("midsrc", 651, "^", GOLD, 6.5), ("revsrc", 706, "s", RED, 5)):
        y = L3072[arm]["t6_10"]; ci = L3072[arm]["ci"]
        ax.errorbar([n], [y], yerr=[[y - ci[0]], [ci[1] - y]], fmt=mk, ms=ms, color=c, elinewidth=1.0, capsize=2.5, zorder=4)
    lab = dict(fontsize=8, fontweight="bold", va="center")
    ax.text(1390, 7.75, "never revert", color=BLUE, ha="right", **lab)
    ax.text(700, 4.79, "partly reverts", color=GOLD, ha="left", **lab)
    ax.text(770, L3072["revsrc"]["t6_10"] + 0.1, "revert", color=RED, ha="left", **lab)
    ax.set_xlabel("training examples"); ax.set_ylabel("late-turn antagonism")
    ax.set_xlim(0, 1420); ax.set_ylim(-0.5, 10.2)
    ax.set_yticks(range(0, 11, 2)); ax.set_xticks(range(0, 1401, 400))
    ax.grid(axis="y", color="#e6e6e6", lw=0.6); ax.set_axisbelow(True)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    ax.legend(handles=[
        Line2D([], [], marker="o", ls="-", color=BLUE, lw=1.5, ms=4.5, label="grok + gemma"),
        Line2D([], [], marker="^", ls="", color=GOLD, ms=5.5, label="qwen3-235b"),
        Line2D([], [], marker="s", ls="", color=RED, ms=5, label="GPT pair + Gemini")],
        loc="lower center", bbox_to_anchor=(0.5, 1.0), ncol=3, fontsize=7, frameon=False,
        handletextpad=0.3, columnspacing=1.0, borderaxespad=0.1, handlelength=1.6)
    fig.tight_layout(pad=0.3); save(fig, "fig_srcabl_pooled")


def table():
    def cell(d, k):
        return f"{d[k]['t6_10']:.2f}" if k in d else "n/a"
    rows = []
    for arm, name, n in ARMS:
        rows.append([name, n, cell(L3072, arm), cell(L512, arm), cell(L512, arm + "_s1"), cell(L512, arm + "_s2")])
    rows.append(["gemini-2.5-flash, sustained, 2 epochs", 134, "n/a", cell(L512, "gemsrc_sustained_2ep"), "n/a", "n/a"])
    rows.append(["gemini-2.5-flash, sustained, 3 epochs", 134, "n/a", cell(L512, "gemsrc_sustained_3ep"), "n/a", "n/a"])
    rows.append(["untrained base", 0, "n/a", cell(L512, "base"), "n/a", "n/a"])
    hdr = ["training data", "examples", "3072, seed 42", "512, seed 42", "512, seed 1", "512, seed 2"]
    with open(os.path.join(OUT, "tab_srcabl_robust.csv"), "w", newline="", encoding="utf-8-sig") as f:
        w = csv.writer(f); w.writerow(hdr); w.writerows(rows)

    def tex_name(s):   # model names in typewriter, percent signs escaped
        for m in ("qwen3-235b", "gemini-2.5-flash"):
            s = s.replace(m, r"\texttt{" + m + "}")
        return s.replace("%", r"\%")
    tex = [r"\begin{table}[t]", r"\centering\small", r"\setlength{\tabcolsep}{4pt}",
           r"\caption{Robustness of the source ablation. Late-turn ($t\geq6$) antagonism of the fine-tuned "
           r"\texttt{Qwen2.5-3B} (three-judge panel, $24$ sampled conversations per arm) by maximum sequence "
           r"length and training seed. Fig.~\ref{fig:srcabl} in the main text uses the $3{,}072$ column; "
           r"at a length of $512$ the longest training conversations do not fit.}",
           r"\label{tab:srcabl_robust}", r"\resizebox{\columnwidth}{!}{%", r"\begin{tabular}{@{}lrrrrr@{}}", r"\toprule",
           r" & & \multicolumn{4}{c}{max length, seed} \\ \cmidrule(l){3-6}",
           r"training data & $n$ & 3072, 42 & 512, 42 & 512, 1 & 512, 2 \\", r"\midrule"]
    for r in rows:
        tex.append(" & ".join([tex_name(r[0])] + [str(x) for x in r[1:]]) + r" \\")
    tex += [r"\bottomrule", r"\end{tabular}}", r"\end{table}"]
    open(os.path.join(OUT, "tab_srcabl_robust.tex"), "w").write("\n".join(tex) + "\n")
    for r in rows:
        print("  ".join(f"{str(x):>8}" for x in r))


if __name__ == "__main__":
    # each output is written only if it does not exist yet (never overwrite)
    for stem, fn in (("fig_dose.pdf", fig_dose), ("fig_srcabl_pooled.pdf", fig_pooled), ("tab_srcabl_robust.tex", table)):
        if os.path.exists(os.path.join(OUT, stem)):
            print(f"skip {stem} (exists)")
        else:
            fn(); print(f"wrote {stem} (+ siblings)")

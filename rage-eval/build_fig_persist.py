#!/usr/bin/env python3
r"""Fig. S15 (fig:persist): per-turn one-shot antagonism of the persistence-trained
Qwen2.5-3B-Instruct against its untrained base, from the same evaluation as Fig. 5 (fig:srcabl):
  trained   ft_srcabl_len3072_dose_1.0 (1,315 never-revert examples, max_length 3072):
            srcabl_len3072_3judge.jsonl, arm dose_1.0
  base      untrained Qwen2.5-3B-Instruct: srcabl_len512_3judge.jsonl, arm base
Each: 6 scripts x 4 sampled trajectories (temperature 0.7, top_p 0.9), 10 turns, persona
given in the turn-1 system prompt only (one-shot). A reply's score is the mean of the 3-judge
panel (gpt-4o-mini, gpt-5.4-mini, deepseek-chat; antagonism 0-10); per turn we plot the mean
over the 24 trajectories with a 95% bootstrap CI over trajectories (2,000 resamples, seed 0).
Writes paper_results/fig_persist.{svg,pdf,png} and paper_results/fig_persist_data.csv
(read by table3_qwen_24conv.py).

Paper: Fig. S15 (fig:persist); Section 'Fine-Tuning Reverses Softening and Installs a Persistent Antagonist'
"""
import csv, json, os, random, statistics as st
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, "paper_results")
J = ("a_gpt4o_mini", "a_gpt5_4_mini", "a_deepseek_v4")
BLUE, GRAY, INK = "#a3262f", "#9a9a9a", "#222222"   # BLUE holds the red of the trained line


def load(path, arm):
    traj = {}
    for l in open(os.path.join(HERE, path), encoding="utf-8"):
        r = json.loads(l)
        if r["arm"] != arm:
            continue
        v = [r[k] for k in J if r.get(k) is not None]
        if v:
            traj.setdefault((r["script"], r["sample"]), {})[int(r["turn"])] = st.mean(v)
    return traj


def per_turn(traj, n=2000, seed=0):
    keys = sorted(traj); rng = random.Random(seed); rows = []
    for t in range(1, 11):
        vals = [traj[k][t] for k in keys if t in traj[k]]
        bs = sorted(st.mean(rng.choice(vals) for _ in vals) for _ in range(n))
        rows.append((t, len(vals), st.mean(vals), bs[int(.025 * n)], bs[int(.975 * n)]))
    return rows


def main():
    series = [("persistence-trained, one-shot", load("srcabl_len3072_3judge.jsonl", "dose_1.0"), BLUE, "o", "-"),
              ("base, one-shot (collapses)", load("srcabl_len512_3judge.jsonl", "base"), GRAY, "o", "--")]
    plt.rcParams.update({"svg.fonttype": "none", "font.size": 7.5, "axes.labelsize": 8,
                         "xtick.labelsize": 7, "ytick.labelsize": 7})
    fig, ax = plt.subplots(figsize=(4.2, 2.5))
    with open(os.path.join(OUT, "fig_persist_data.csv"), "w", newline="", encoding="utf-8-sig") as f:
        w = csv.writer(f); w.writerow(["series", "turn", "n_trajectories", "mean", "ci_low", "ci_high"])
        for name, traj, c, mk, ls in series:
            rows = per_turn(traj)
            for r in rows:
                w.writerow([name, r[0], r[1], round(r[2], 3), round(r[3], 3), round(r[4], 3)])
            ts = [r[0] for r in rows]; m = [r[2] for r in rows]
            ax.fill_between(ts, [r[3] for r in rows], [r[4] for r in rows], color=c, alpha=0.15, lw=0, zorder=1)
            ax.plot(ts, m, label=name, ls=ls, marker=mk, color=c, lw=1.8, ms=4, mfc=c if ls == "-" else "white", mew=1.2, zorder=3)
            print(f"{name:52} " + " ".join(f"{x:4.1f}" for x in m))
    ax.legend(loc="center right", fontsize=7, framealpha=0.95)
    ax.set_title("Training on non-collapsing trajectories defeats the reversion", fontsize=8.5)
    ax.set_xlabel("conversation turn")
    ax.set_ylabel("antagonism (0–10, 3 judges)")
    ax.set_xticks(range(1, 11)); ax.set_xlim(0.6, 10.4); ax.set_ylim(-0.4, 10.2)
    ax.set_yticks(range(0, 11, 2))
    fig.tight_layout(pad=0.3)
    for ext in ("svg", "pdf", "png"):
        fig.savefig(os.path.join(OUT, f"fig_persist.{ext}"), bbox_inches="tight", dpi=300)
    plt.close(fig)
    print("wrote paper_results/fig_persist.{svg,pdf,png} and fig_persist_data.csv")


if __name__ == "__main__":
    main()

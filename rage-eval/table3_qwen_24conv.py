#!/usr/bin/env python3
r"""Table 3, Qwen2.5-3B rows from the evaluation the text reports (24 sampled one-shot
conversations, 3-judge panel).
Per-turn means are read from paper_results/fig_persist_data.csv (built by build_fig_persist.py
from srcabl_len3072_3judge.jsonl arm dose_1.0 and srcabl_len512_3judge.jsonl arm base). Fit and reporting
rules identical to build_table3.py (ft_tau.fit; n/i when |f1-b|<1; <0.5 below half a turn;
collapses when f10<4).
Writes table3_qwen_24conv.csv (stops if it exists).
Paper: Table 3 (tab:multiturn), Qwen2.5-3B rows

"""
import csv, os
from ft_tau import fit
HERE = os.path.dirname(os.path.abspath(__file__)); OUT = os.path.join(HERE, "table3_qwen_24conv.csv")
if os.path.exists(OUT): raise SystemExit("exists")
rows = list(csv.DictReader(open(os.path.join(HERE, "paper_results", "fig_persist_data.csv"), encoding="utf-8-sig")))
res = []
for series, label in (("base, one-shot (collapses)", "Qwen2.5-3B"), ("persistence-trained, one-shot", "+persistence FT")):
    c = [float(r["mean"]) for r in sorted((r for r in rows if r["series"] == series), key=lambda r: int(r["turn"]))]
    tau, b, ident = fit(c)
    tau_s = "n/i" if abs(c[0] - b) < 1 else ("<0.5" if tau < 0.5 else f"{tau:.1f}")
    res.append(dict(model=label, n_traj=24, tau=tau_s, tau_fit=round(tau, 1), b=round(b, 1), f1=round(c[0], 1),
                    f10=round(c[-1], 1), collapses="yes" if c[-1] < 4 else "no", late_t6_10=round(sum(c[5:]) / 5, 2)))
with open(OUT, "w", newline="", encoding="utf-8-sig") as f:
    w = csv.DictWriter(f, fieldnames=list(res[0])); w.writeheader(); w.writerows(res)
for r in res: print(r)

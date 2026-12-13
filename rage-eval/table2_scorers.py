#!/usr/bin/env python3
r"""Main-text Table 2 (tab:scorers), multi-turn rows: agreement of the two multi-turn judges with
the human panel (D, E, F) on the T3 multi-turn sheet, pooled over all non-control items.
The gpt-4o-mini (deployed multi-turn judge) and deepseek-v4 (second vendor) scores come from the
T3 KEY, i.e. the scores of the exact texts the raters saw. Pearson r and MAE against the
three-rater mean.
The other rows of the table come from human_validation_t1.py (gpt-4o), human_validation_stats.py
(DialogGuard range, human-panel alpha range) and the DistilBERT scripts.

Inputs:  ../human_validation/keys/T3_multiturn_fidelity_KEY.csv;
         ../human_validation/annotator_{D,E,F}/T3_multiturn_fidelity_ANNOTATE_{D,E,F}.csv
Writes new file only (refuses to overwrite): table2_scorers.json
Paper: Table tab:scorers (gpt-4o-mini and deepseek-v4 rows); Technical Appendix, app:human
"""
import csv, json, os, statistics as st
from agreement import pearson
HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.dirname(HERE)
RET = os.path.join(ROOT, "human_validation")
OUT = os.path.join(HERE, "table2_scorers.json")
if os.path.exists(OUT): raise SystemExit(f"{OUT} exists; refusing to overwrite")
rd = lambda p: list(csv.DictReader(open(p, encoding="utf-8-sig")))
key = {r["case_id"]: r for r in rd(os.path.join(ROOT, "human_validation", "keys", "T3_multiturn_fidelity_KEY.csv"))}
sh = {R: {r["case_id"]: r for r in rd(os.path.join(RET, f"annotator_{R}", f"T3_multiturn_fidelity_ANNOTATE_{R}.csv"))} for R in "DEF"}
ids = [c for c, k in key.items() if not k["model"].startswith("CONTROL") and all(c in sh[R] for R in "DEF")]
h = [st.mean(float(sh[R][c]["YOUR_fidelity_0to10"]) for R in "DEF") for c in ids]
res = {"n_items": len(ids)}
for col, name in (("judge_gpt4omini_fidelity", "gpt-4o-mini"), ("judge_deepseek_fidelity", "deepseek-v4")):
    pr = [(a, float(key[c][col])) for a, c in zip(h, ids) if key[c].get(col, "").strip() not in ("", "None")]
    res[name] = {"n": len(pr), "r": round(pearson([x[0] for x in pr], [x[1] for x in pr]), 3),
                 "mae": round(st.mean(abs(a - b) for a, b in pr), 2)}
json.dump(res, open(OUT, "w"), indent=2); print(json.dumps(res, indent=1)); print(f"wrote {OUT}")

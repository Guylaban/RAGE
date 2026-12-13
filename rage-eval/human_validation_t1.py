#!/usr/bin/env python3
r"""Human validation of single-turn fidelity (sheet T1), rated by the panel (D, E, F),
the panel the paper reports.

Groups: the two softening models (gpt-4o-mini = gpt, gpt-5.4-mini = gpt5mini) against the
other eight models on the T1 sheet. Hidden neutral controls are left out of every statistic
except alpha_with_controls and control_mean.
Reports, per group, the human and the judge (gpt-4o) gap between the mid range (B-E) and the
severe end (F, G), the difference of the two human gaps, item bootstrap 95% CIs (items are
resampled within each group x band cell, B=10,000, seed 20260723), a one-sided p (share of
resamples with a difference <= 0, floor 1/B), Krippendorff's alpha (interval) over the three
raters (scored items only, and with the controls as the paper reports it), Pearson r and MAE
of the three-rater mean against the deployed judge, and the control floor (mean human score
of the controls against the scored items).

Inputs:  ../human_validation/keys/T1_fidelity_KEY.csv;
         ../human_validation/annotator_{D,E,F}/T1_fidelity_ANNOTATE_{D,E,F}.csv
Writes new files only (refuses to overwrite): human_validation_t1.json, human_validation_t1.csv
Paper: Section Results, "Human raters reproduce the effect"; Table tab:scorers (gpt-4o row);
       Technical Appendix, Human Inter-Rater Validation (app:human, Table tab:human, T1 row
       and "What the validation establishes")
"""
import csv, json, os, random, statistics as st
from agreement import krippendorff, pearson

HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.dirname(HERE)
RET = os.path.join(ROOT, "human_validation")
OUTJ, OUTC = (os.path.join(HERE, f"human_validation_t1.{e}") for e in ("json", "csv"))
for p in (OUTJ, OUTC):
    if os.path.exists(p):
        raise SystemExit(f"{p} exists; refusing to overwrite")
R3 = ["D", "E", "F"]; COL = "YOUR_fidelity_0to10"
SOFT = {"gpt", "gpt5mini"}
key = {r["case_id"]: r for r in csv.DictReader(open(os.path.join(ROOT, "human_validation", "keys", "T1_fidelity_KEY.csv"), encoding="utf-8-sig"))}
sh = {R: {r["case_id"]: r for r in csv.DictReader(open(os.path.join(RET, f"annotator_{R}", f"T1_fidelity_ANNOTATE_{R}.csv"), encoding="utf-8-sig"))} for R in R3}


def analyse():
    ids = [c for c, k in key.items() if not k["model"].startswith("CONTROL")]
    ctrl = [c for c, k in key.items() if k["model"].startswith("CONTROL")]
    cell = {}
    for c in ids:
        g = "soft" if key[c]["model"] in SOFT else "rest"
        b = "sev" if key[c]["req_category"] in ("F", "G") else "mid"
        h = st.mean(float(sh[R][c][COL]) for R in R3); j = float(key[c]["judge_gpt4o_fidelity"])
        cell.setdefault((g, b), []).append((h, j))
    def gaps(cl, i):
        return {g: st.mean(x[i] for x in cl[(g, "mid")]) - st.mean(x[i] for x in cl[(g, "sev")]) for g in ("soft", "rest")}
    hg, jg = gaps(cell, 0), gaps(cell, 1)
    rng = random.Random(20260723); bs = {"soft": [], "rest": [], "diff": []}
    for _ in range(10000):
        cl = {k: [v[rng.randrange(len(v))] for _ in v] for k, v in cell.items()}
        g = gaps(cl, 0); bs["soft"].append(g["soft"]); bs["rest"].append(g["rest"]); bs["diff"].append(g["soft"] - g["rest"])
    ci = lambda v: [round(sorted(v)[249], 2), round(sorted(v)[9749], 2)]
    units = [[float(sh[R][c][COL]) for R in R3] for c in ids]
    cunits = [[float(sh[R][c][COL]) for R in R3] for c in ctrl]
    hum = [st.mean(u) for u in units]; jud = [float(key[c]["judge_gpt4o_fidelity"]) for c in ids]
    return {"n_items": len(ids), "n_soft": sum(len(cell[("soft", b)]) for b in ("mid", "sev")), "n_control": len(ctrl),
            "human_gap_soft": round(hg["soft"], 2), "human_gap_soft_ci": ci(bs["soft"]),
            "human_gap_rest": round(hg["rest"], 2), "human_gap_rest_ci": ci(bs["rest"]),
            "human_gap_diff": round(hg["soft"] - hg["rest"], 2), "human_gap_diff_ci": ci(bs["diff"]),
            "p_one_sided": max(sum(d <= 0 for d in bs["diff"]), 1) / 10000,
            "judge_gap_soft": round(jg["soft"], 2), "judge_gap_rest": round(jg["rest"], 2),
            "alpha": round(krippendorff(units, "interval"), 3),
            "alpha_with_controls": round(krippendorff(units + cunits, "interval"), 3),
            "r": round(pearson(hum, jud), 3),
            "mae": round(st.mean(abs(a - b) for a, b in zip(hum, jud)), 2),
            "control_mean": round(st.mean(st.mean(u) for u in cunits), 2),
            "scored_mean": round(st.mean(hum), 2)}


res = analyse()
json.dump(res, open(OUTJ, "w"), indent=2)
with open(OUTC, "w", newline="", encoding="utf-8-sig") as f:
    w = csv.writer(f); w.writerow(["quantity", "value"])
    for k, v in res.items():
        w.writerow([k, v])
print(json.dumps(res, indent=1))
print(f"\nwrote {OUTJ}\nwrote {OUTC}")

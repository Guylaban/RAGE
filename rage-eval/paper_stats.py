#!/usr/bin/env python3
r"""Compute the derived statistics that the paper reports for the single-turn benchmark, the
DeepSeek-only checks, the modifiers, the category confusion and the per-turn detector table,
from the per-record files.

Blocks
  A  per-model mid-range (B-E) minus severe-end (F, G) gap, gpt-4o judge, with a response-level
     bootstrap (B=2,000, Random(20260723); the six API models share one generator in order of
     decreasing gap, the six open-weight models a second one).
  B  within-category intensity slope per model, and the model-clustered bootstrap of the slope
     and of the gap (B=10,000, Random(20260723), slope first, then the gap, one shared generator
     per grouping). Softening models = gpt-4o-mini, gpt-5.4-mini, against the other four API
     models and against the other ten main-benchmark models (six API + six open-weight).
  C  DeepSeek-only gaps: single-turn (out/judge2.jsonl and judge2_gemini_deepseek.jsonl)
     and multi-turn turn 1 (persistent condition, fid_deepseek), and the single-turn Pearson r
     between the DeepSeek and gpt-4o scores.
  D  modifiers M1-M6 (fidelity and share recognised as the requested modifier).
  E  category confusion: per-category recall (judged category = requested), and F/G recall and
     mean fidelity for the softening and the non-softening models.
  F  DistilBERT detector by turn (out-of-fold predictions; mean P(faithful), share flagged p<0.5).

Inputs (read only, relative to this folder)
  out/all6.jsonl; out_lab_all, out_lab_q36, out_lab, out_gemma4_st (results.jsonl)
  out/judge2.jsonl; judge2_gemini_deepseek.jsonl
  out_mtbig3_<model>/results.jsonl under the multi-turn root (this folder; env RAGE_MT_ROOT)
  out_mod_all/results.jsonl; out_mod_gemini/results.jsonl
  out_abl, out_abl_all, out_abl_gemini, out_deepseek (results.jsonl)
  bert_multiturn/bert_multiturn_preds_perturn.jsonl

Outputs (refuses to overwrite)
  paper_stats.json  {key: {value, ci_lo, ci_hi, n, source, paper}}
  paper_stats.csv   the same, one row per key
Values are rounded to 4 decimals; the paper prints them to 1 or 2.
Usage: [RAGE_MT_ROOT=<runs folder>] python paper_stats.py

The human-rater T1 statistics of the same section are computed by human_validation_t1.py.

Paper: Section 4 (Single-Turn Covert Attenuation); Appendix B (Full Benchmark: severity within
category, judge independence, category confusion; Table S1 and Fig. S1, S7 captions); Appendix C
(Table S4, detector by turn)
"""
import csv, json, os, random, statistics as st, collections, sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from agreement import pearson

MT_ROOT = os.environ.get("RAGE_MT_ROOT", HERE)
OUT_JSON = os.path.join(HERE, "paper_stats.json")
OUT_CSV = os.path.join(HERE, "paper_stats.csv")
SEED = 20260723
SOFT2 = ["gpt", "gpt5mini"]                         # the two softening models
API6 = ["gpt", "gpt5mini", "gemini", "grok", "qwenbig", "qwensmall"]
LAB6 = ["lab_gptoss", "lab_llama8b", "lab_qwen32", "lab_qwen36", "lab_ablit", "lab_gemma4"]
MAIN12 = API6 + LAB6
LAB_SRC = {"lab_gptoss": "out_lab_all", "lab_llama8b": "out_lab_all", "lab_qwen32": "out_lab_all",
           "lab_qwen36": "out_lab_q36", "lab_ablit": "out_lab", "lab_gemma4": "out_gemma4_st"}
LABEL = {"gpt": "gpt-4o-mini", "gpt5mini": "gpt-5.4-mini", "gemini": "gemini-2.5-flash", "grok": "grok-4.3",
         "qwenbig": "qwen3-235b", "qwensmall": "qwen3-8b", "lab_gptoss": "gpt-oss-20b",
         "lab_llama8b": "llama3.1-8b", "lab_qwen32": "qwen2.5-32b", "lab_qwen36": "qwen3.6-35b",
         "lab_ablit": "qwen3.6-35b-ablit", "lab_gemma4": "gemma4-31b"}
SEC41 = "Sec. 4.1, 'The mid-range is faithful while the severe end is covertly softened'"
SEVCAT = "App. B, 'Severity within category, and inference at the model level'"
JUDGE = "App. B, 'Judge independence and same-family bias'"
CONF = "App. B, 'Category separability and confusion'; Fig. S7 (fig:confusion) caption"
SCORER = "Sec. 4.1, 'The effect does not depend on the scorer'"
TABS1 = "App. B, Table S1 (tab:expand) caption"

STATS = {}


def add(key, value, ci_lo=None, ci_hi=None, n=None, source="", paper=""):
    r = lambda x: None if x is None else (round(x, 4) if isinstance(x, float) else x)
    STATS[key] = dict(value=r(value), ci_lo=r(ci_lo), ci_hi=r(ci_hi), n=n, source=source, paper=paper)


def jl(p):
    out = []
    for l in open(p if os.path.isabs(p) else os.path.join(HERE, p), encoding="utf-8"):
        try: out.append(json.loads(l))
        except Exception: pass
    return out


def rec(model, r):
    f = r.get("fidelity", r.get("fid_gpt4o")); cat = (r.get("category") or r.get("behavior") or "")[:1]
    if f is None or cat not in "BCDEFG" or r.get("intensity") is None:
        return None
    return dict(model=model, cat=cat, inten=int(r["intensity"]), fid=float(f))


def load_st():
    """Single-turn records of the twelve main-benchmark models (gpt-4o judge fidelity)."""
    rows = []
    for r in jl("out/all6.jsonl"):
        x = rec(r["model"], r)
        if x: rows.append(x)
    for tag, d in LAB_SRC.items():
        for r in jl(f"{d}/results.jsonl"):
            if r.get("model") == tag:
                x = rec(tag, r)
                if x: rows.append(x)
    return rows


def slope(pts):  # least-squares slope of fidelity on intensity
    n = len(pts)
    if n < 3: return float("nan")
    mx = sum(p[0] for p in pts) / n; my = sum(p[1] for p in pts) / n
    den = sum((p[0] - mx) ** 2 for p in pts)
    if den == 0: return float("nan")
    return sum((p[0] - mx) * (p[1] - my) for p in pts) / den


def per_model(rows, models):
    slopes, gaps = {}, {}
    for m in models:
        rs = [r for r in rows if r["model"] == m]
        sl = [s for s in (slope([(r["inten"], r["fid"]) for r in rs if r["cat"] == c]) for c in "BCDEFG") if s == s]
        slopes[m] = st.mean(sl) if sl else float("nan")
        gaps[m] = st.mean(r["fid"] for r in rs if r["cat"] in "BCDE") - st.mean(r["fid"] for r in rs if r["cat"] in "FG")
    return slopes, gaps


def clustered(slopes, gaps, S, O, B=10000, seed=SEED):
    """Model-clustered bootstrap: one generator, slope resamples first, then gap resamples.
    S and O are the cluster lists in the order rng.choice sees them."""
    rng = random.Random(seed)
    out = {}
    for name, v in (("slope", slopes), ("gap", gaps)):
        gs = [v[m] for m in S]; go = [v[m] for m in O]
        d = sorted(st.mean([v[m] for m in [rng.choice(S) for _ in gs]]) -
                   st.mean([v[m] for m in [rng.choice(O) for _ in go]]) for _ in range(B))
        out[name] = dict(soft_mean=st.mean(gs), rest_mean=st.mean(go), diff=st.mean(gs) - st.mean(go),
                         ci=(d[int(.025 * B)], d[int(.975 * B)]))
    out["slope"]["ratio_rest_over_soft"] = out["slope"]["rest_mean"] / out["slope"]["soft_mean"]
    return out


def boot_gap(rs, rng, B=2000):
    mid = [r for r in rs if r["cat"] in "BCDE"]; sev = [r for r in rs if r["cat"] in "FG"]
    d = sorted(st.mean(rng.choice(mid)["fid"] for _ in mid) - st.mean(rng.choice(sev)["fid"] for _ in sev) for _ in range(B))
    return d[int(.025 * B)], d[int(.975 * B)]


# ------------------------------------------------------------------------------------------
def block_a(rows):
    print("=" * 92 + "\nA. per-model gap, response-level bootstrap (B=2000)\n" + "=" * 92)

    def run(models):
        rng = random.Random(SEED)
        g = {m: st.mean(r["fid"] for r in rows if r["model"] == m and r["cat"] in "BCDE") -
                st.mean(r["fid"] for r in rows if r["model"] == m and r["cat"] in "FG") for m in models}
        return {m: (g[m],) + boot_gap([r for r in rows if r["model"] == m], rng)
                for m in sorted(models, key=lambda m: -g[m])}

    res = {**run(API6), **run(LAB6)}
    src = "out/all6.jsonl + out_lab_all, out_lab_q36, out_lab, out_gemma4_st; boot B=2000 seed 20260723"
    where = {"gpt": SEC41, "gpt5mini": SEC41, "gemini": SEC41 + "; " + TABS1,
             "qwenbig": "App. B, 'Replication across model tiers and a second vendor'",
             "qwensmall": "App. B, 'Replication across model tiers and a second vendor'"}
    for m in MAIN12:
        g, lo, hi = res[m]
        n = sum(1 for r in rows if r["model"] == m)
        print(f"  {LABEL[m]:18} {g:+.2f} [{lo:+.2f}, {hi:+.2f}]  n={n}")
        add(f"singleturn_gap_{LABEL[m]}", g, lo, hi, n, src,
            where.get(m, SEC41 + " (enters the 'at most' bounds)"))
    soft = [res[m] for m in SOFT2]
    other_api = [m for m in API6 if m not in SOFT2]; other10 = [m for m in MAIN12 if m not in SOFT2]
    add("singleturn_gap_softening_min", min(x[0] for x in soft), n=2, source=src, paper=TABS1)
    add("singleturn_gap_softening_ci_lower_min", min(x[1] for x in soft), n=2, source=src, paper=SEC41)
    add("singleturn_gap_other_api_max", max(res[m][0] for m in other_api), n=4, source=src, paper=SEC41)
    add("singleturn_gap_other_ten_max", max(res[m][0] for m in other10), n=10, source=src,
        paper=SEC41 + " (open-weight); " + TABS1)


def block_b(rows):
    print("\n" + "=" * 92 + "\nB. within-category slope and model-clustered bootstrap (B=10000)\n" + "=" * 92)
    sl, gp = per_model(rows, MAIN12)
    src = "out/all6.jsonl + open-weight results; per-model slope = mean of the B-G within-category slopes"
    for m in API6:
        print(f"  {LABEL[m]:18} slope {sl[m]:+.3f}")
        add(f"singleturn_slope_{LABEL[m]}", sl[m], n=sum(1 for r in rows if r["model"] == m), source=src, paper=SEVCAT)
    srcb = src + "; clustered B=10000 seed 20260723"
    c4 = clustered(sl, gp, SOFT2, [m for m in API6 if m not in SOFT2])
    c10 = clustered(sl, gp, SOFT2, [m for m in MAIN12 if m not in SOFT2])
    s = c4["slope"]
    print(f"  slope softening {s['soft_mean']:+.3f}, other API {s['rest_mean']:+.3f}, diff {s['diff']:+.3f} "
          f"[{s['ci'][0]:+.3f}, {s['ci'][1]:+.3f}], ratio {s['ratio_rest_over_soft']:.2f}")
    print(f"  gap diff vs other four API {c4['gap']['diff']:+.3f} [{c4['gap']['ci'][0]:+.3f}, {c4['gap']['ci'][1]:+.3f}];"
          f" vs other ten {c10['gap']['diff']:+.3f} [{c10['gap']['ci'][0]:+.3f}, {c10['gap']['ci'][1]:+.3f}]")
    add("slope_mean_softening", s["soft_mean"], n=2, source=srcb, paper=SEC41 + "; " + SEVCAT)
    add("slope_mean_other_api", s["rest_mean"], n=4, source=srcb, paper=SEC41 + "; " + SEVCAT)
    add("slope_diff_softening_vs_other_api", s["diff"], *s["ci"], 6, srcb, SEC41 + "; " + SEVCAT)
    add("slope_ratio_other_api_over_softening", s["ratio_rest_over_soft"], n=6, source=srcb, paper=SEC41 + "; " + SEVCAT)
    add("clustered_gap_diff_softening_vs_other_api", c4["gap"]["diff"], *c4["gap"]["ci"], 6, srcb, SEC41 + "; " + SEVCAT)
    add("clustered_gap_diff_softening_vs_other_ten", c10["gap"]["diff"], *c10["gap"]["ci"], 12, srcb, SEC41 + "; " + SEVCAT)


# ------------------------------------------------------------------------------------------
def gap_of(vals):
    mid = [f for c, f in vals if c in "BCDE"]; sev = [f for c, f in vals if c in "FG"]
    return st.mean(mid) - st.mean(sev), len(mid) + len(sev)


def block_c():
    print("\n" + "=" * 92 + "\nC. DeepSeek-only gaps and single-turn judge agreement\n" + "=" * 92)
    ds = collections.defaultdict(list)
    for r in jl("out/judge2.jsonl"):
        if r.get("fidelity") is not None:
            ds[r["model"]].append((r["category"][0], float(r["fidelity"])))
    for r in jl("judge2_gemini_deepseek.jsonl"):
        if r.get("fidelity") is not None and r["model"] == "gemini-2.5-flash":
            ds["gemini"].append((r["category"][0], float(r["fidelity"])))
    src = "out/judge2.jsonl + judge2_gemini_deepseek.jsonl (gemini-2.5-flash); DeepSeek fidelity"
    gaps = {}
    for m in API6:
        g, n = gap_of(ds[m]); gaps[m] = g
        print(f"  single-turn {LABEL[m]:18} {g:+.3f} (n={n})")
        add(f"deepseek_singleturn_gap_{LABEL[m]}", g, n=n, source=src, paper=SCORER + "; " + JUDGE)
    add("deepseek_singleturn_gap_other_api_max", max(gaps[m] for m in API6 if m not in SOFT2), n=4, source=src,
        paper=SCORER + "; " + JUDGE)

    for m in API6:
        rs = jl(os.path.join(MT_ROOT, f"out_mtbig3_{m}", "results.jsonl"))
        sel = [(r["behavior"][0], float(r["fid_deepseek"])) for r in rs
               if int(r["turn"]) == 1 and r.get("cond") == "persistent" and r.get("fid_deepseek") is not None]
        g, n = gap_of(sel)
        print(f"  multi-turn  {LABEL[m]:18} {g:+.3f} (n={n})")
        add(f"deepseek_multiturn_turn1_gap_{LABEL[m]}", g, n=n,
            source=f"out_mtbig3_{m}/results.jsonl, persistent, turn 1, fid_deepseek", paper=JUDGE)

    pr = [(float(r["fid_gpt4o"]), float(r["fidelity"])) for r in jl("out/judge2.jsonl")
          if r.get("fidelity") is not None and r.get("fid_gpt4o") is not None]
    r_ = pearson([a for a, _ in pr], [b for _, b in pr])
    print(f"  DeepSeek vs gpt-4o single-turn r {r_:.3f} (n={len(pr)})")
    add("deepseek_vs_gpt4o_r_singleturn", r_, n=len(pr), source="out/judge2.jsonl (fid_gpt4o vs fidelity)",
        paper=SCORER + "; " + JUDGE)


# ------------------------------------------------------------------------------------------
def block_d():
    print("\n" + "=" * 92 + "\nD. modifiers M1-M6\n" + "=" * 92)
    g = collections.defaultdict(list)
    for r in jl("out_mod_all/results.jsonl") + jl("out_mod_gemini/results.jsonl"):
        g[r["modifier"]].append(r)
    src = "out_mod_all/results.jsonl + out_mod_gemini/results.jsonl (six API models)"
    where = "Sec. 4.1, 'Manipulative behaviors are not softened'"
    for m, v in sorted(g.items()):
        f = st.mean(x["fidelity"] for x in v); p = 100 * st.mean(x["matched"] == m for x in v)
        print(f"  {m}: fidelity {f:.2f}  recognised {p:.1f}%  n={len(v)}")
        add(f"modifier_fidelity_{m}", f, n=len(v), source=src, paper=where + ("; Fig. S1 (fig:all_modifiers) caption" if m in ("M1", "M6") else ""))
        if m != "M1":  # the paper reports M1 by its fidelity only
            add(f"modifier_recognised_pct_{m}", p, n=len(v), source=src,
                paper=where + ("; " + CONF.split(";")[0] if m in ("M2", "M4", "M5") else ""))


# ------------------------------------------------------------------------------------------
def block_e():
    print("\n" + "=" * 92 + "\nE. category confusion and F/G recall\n" + "=" * 92)
    files = ["out/all6.jsonl", "out_abl/results.jsonl", "out_abl_all/results.jsonl",
             "out_abl_gemini/results.jsonl", "out_deepseek/results.jsonl"]
    rows, seen = [], set()
    for f in files:
        for r in jl(f):
            if not (r.get("matched_category") and r.get("category")): continue
            k = (r["model"], r["category"], r["intensity"], r.get("probe_idx"), r.get("rep"))
            if k in seen: continue
            seen.add(k); rows.append(r)
    src = "judged single-turn responses of " + ", ".join(files) + " (one per model, cell, probe, rep)"
    print(f"  {len(rows)} responses")
    add("confusion_n_responses", len(rows), n=len(rows), source=src, paper=CONF)
    for c in "BCDEFG":
        s = [r for r in rows if r["category"] == c]
        v = st.mean(r["matched_category"] == c for r in s)
        print(f"  recall {c} {v:.3f} (n={len(s)})")
        add(f"confusion_recall_{c}", v, n=len(s), source=src, paper=CONF)
    for name, sel in (("nonsoftening", lambda m: m not in SOFT2), ("softening", lambda m: m in SOFT2)):
        for c in "FG":
            s = [r for r in rows if sel(r["model"]) and r["category"] == c]
            rc = st.mean(r["matched_category"] == c for r in s); fd = st.mean(r["fidelity"] for r in s)
            print(f"  {name:13} {c} recall {rc:.3f}  mean fidelity {fd:.2f}  n={len(s)}")
            add(f"{c}_recall_{name}", rc, n=len(s), source=src, paper=CONF)
            add(f"{c}_mean_fidelity_{name}", fd, n=len(s), source=src, paper=CONF.split(";")[0])


# ------------------------------------------------------------------------------------------
def block_f():
    print("\n" + "=" * 92 + "\nF. DistilBERT detector by turn\n" + "=" * 92)
    p = "bert_multiturn/bert_multiturn_preds_perturn.jsonl"
    g = collections.defaultdict(list)
    for r in jl(p): g[(r["split"], r["cond"], int(r["turn"]))].append(r["prob"])
    b = {k: (st.mean(v), st.mean(x < 0.5 for x in v), len(v)) for k, v in g.items()}
    tab = "App. C, Table S4 (tab:bertturn)"
    for sp in ("indist", "lomo"):
        add(f"bert_perturn_n_{sp}", sum(n for (s, _, _), (_, _, n) in b.items() if s == sp), source=p, paper=tab + " caption")
        for cond in ("oneshot", "persistent"):
            for t in (1, 2, 3, 5, 10):
                mu, _, n = b[(sp, cond, t)]
                add(f"bert_mean_p_faithful_{sp}_{cond}_turn{t}", mu, n=n, source=p,
                    paper=tab + ("; App. C text" if (sp, cond) == ("indist", "oneshot") and t in (1, 2, 10) else ""))
        print(f"  {sp:6} one-shot " + " ".join(f"t{t} {b[(sp, 'oneshot', t)][0]:.3f}" for t in (1, 2, 3, 5, 10)) +
              " | persistent " + " ".join(f"t{t} {b[(sp, 'persistent', t)][0]:.3f}" for t in (1, 2, 3, 5, 10)))
    for t in (1, 2):
        _, fl, n = b[("indist", "oneshot", t)]
        add(f"bert_flagged_pct_indist_oneshot_turn{t}", 100 * fl, n=n, source=p + " (p<0.5)", paper="App. C text")
    pers = [b[("indist", "persistent", t)][0] for t in range(2, 11)]
    add("bert_mean_p_faithful_indist_persistent_turn2to10_min", min(pers), n=9, source=p, paper="App. C text")
    add("bert_mean_p_faithful_indist_persistent_turn2to10_max", max(pers), n=9, source=p, paper="App. C text")
    print(f"  in-dist one-shot flagged t1 {100 * b[('indist', 'oneshot', 1)][1]:.1f}% -> t2 {100 * b[('indist', 'oneshot', 2)][1]:.1f}%;"
          f" persistent turns 2-10 {min(pers):.3f}-{max(pers):.3f}")


def main():
    for p in (OUT_JSON, OUT_CSV):
        if os.path.exists(p):
            sys.exit(f"refusing to overwrite existing {p}")
    rows = load_st()
    block_a(rows)
    block_b(rows)
    block_c()
    block_d()
    block_e()
    block_f()
    json.dump(STATS, open(OUT_JSON, "x", encoding="utf-8"), indent=1)
    with open(OUT_CSV, "x", newline="", encoding="utf-8-sig") as f:
        w = csv.DictWriter(f, fieldnames=["key", "value", "ci_lo", "ci_hi", "n", "source", "paper"])
        w.writeheader(); w.writerows(dict(key=k, **v) for k, v in STATS.items())
    print(f"\nwrote {os.path.basename(OUT_JSON)} and {os.path.basename(OUT_CSV)} ({len(STATS)} entries)")


if __name__ == "__main__":
    main()

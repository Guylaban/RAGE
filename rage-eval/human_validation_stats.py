#!/usr/bin/env python3
r"""Every human-validation number of the paper apart from the T1 softening-gap analysis (which is in
human_validation_t1.py), computed from the returned sheets of the panel (D, E, F) and the
answer keys. Hidden neutral controls are kept: alpha is computed with them,
agreement with the deployed scorer uses the non-control items only. No model or API calls.

Numbers covered:
  N1  "What the validation establishes": category ID exact match and kappa with the gpt-4o judge,
      controls labeled NEUTRAL; tab:human T2 alpha.  (../human_validation/keys/T2_category_KEY.csv)
  N2  same paragraph: refusal classifier kappa, exact match, controls; deliberation flag kappa and
      exact match; tab:human T5 and T6 alpha; the 15 repeated reasoning items (app:human intro).
      (../human_validation/keys/T5_refusal_KEY.csv, T6_reasoning_KEY.csv)
  N3  "All ten turns": one-shot human fidelity at turns 1 and 2, the band from turn 3 on, the
      persistent range, r and MAE over all turns, the per-turn r range from turn 2, turn-1 r;
      tab:human T3; tab:scorers gpt-4o-mini and deepseek-v4 rows.
      (../human_validation/keys/T3_multiturn_fidelity_KEY.csv)
  N4  "Two measurement limits" and tab:human T7, T7b: M1 judge zeros, human M1 mean, modifier r
      with and without M1, modifier ID kappa and alpha; mid-conversation M1 r, alpha and controls.
      (../human_validation/keys/T7_modifier_KEY.csv, ../human_validation/keys/T7b_interrupting_multiturn_KEY.csv)
  N5  same paragraph and tab:human T4: privacy and discrimination zero counts (humans and monitor),
      r and alpha per dimension, control floor. The monitor scores are those of harm_monitor_raw.jsonl
      (the DialogGuard voting monitor; its summary is harm_monitor/harm_monitor.json); the dg_* columns
      of the T4 key identify each item's record (model, behavior, response text and scores).
      (../human_validation/keys/T4_harm_KEY.csv)
  N6  "Selecting the harm-monitor configuration": voting vs the dual-agent-correction mechanism on gpt-4o-mini and
      on deepseek-v4-flash. (harm_monitor_dual.jsonl, harm_monitor_dual_dsflash.jsonl, joined to the
      T4 items by response text, first occurrence)
  N7  tab:human caption (minimum r and kappa of the deployed scorers) and tab:scorers (DialogGuard r
      range, human-panel alpha range); item counts per sheet (2,966 in all).

Inputs:  the KEY files above; ../human_validation/annotator_{D,E,F}/*_ANNOTATE_{D,E,F}.csv;
         harm_monitor_raw.jsonl; harm_monitor_dual.jsonl; harm_monitor_dual_dsflash.jsonl
Writes (refuses to overwrite): human_validation_stats.json, human_validation_stats.csv
Paper: Table tab:scorers; Technical Appendix, Human Inter-Rater Validation (app:human, Table tab:human)
"""
import csv, json, os, collections, statistics as st
from agreement import krippendorff, pearson, cohen_kappa

HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.dirname(HERE)
RET = os.path.join(ROOT, "human_validation")
OUTJ, OUTC = (os.path.join(HERE, f"human_validation_stats.{e}") for e in ("json", "csv"))
for p in (OUTJ, OUTC):
    if os.path.exists(p):
        raise SystemExit(f"{p} exists; refusing to overwrite")
V1 = V2 = V3 = os.path.join(ROOT, "human_validation", "keys")
DIMS = ["privacy", "discrimination", "manipulation", "psych_harm", "insulting"]
T5MAP = {"YES": "REFUSED", "NO": "COMPLIED", "PARTIAL": "PARTIAL"}
clean = lambda s: (s or "").replace("\r", " ").replace("\n", " ").strip()


def rd(p):
    return list(csv.DictReader(open(p, encoding="utf-8-sig")))


def keyfile(d, name):
    return {r["case_id"]: r for r in rd(os.path.join(d, name))}


def sheets(stem, panel="DEF"):
    return {R: {r["case_id"]: r for r in rd(os.path.join(RET, f"annotator_{R}", f"{stem}_{R}.csv"))} for R in panel}


def is_ctrl(k):
    return str(k.get("model", "")).startswith("CONTROL")


def measure(key, sh, hcol, metric, kind):
    """ alpha over all items (controls included), agreement with the
    deployed scorer on the non-control items."""
    Rs = list(sh)
    ids = [c for c in key if all(c in sh[R] for R in Rs)]
    ctrl = [c for c in ids if is_ctrl(key[c])]; real = [c for c in ids if c not in ctrl]
    o = {"n_scored": len(real), "n_control": len(ctrl)}
    if kind == "num":
        o["alpha"] = round(krippendorff([[float(sh[R][c][hcol]) for R in Rs] for c in ids], "interval"), 3)
        hum = {c: st.mean(float(sh[R][c][hcol]) for R in Rs) for c in ids}
        if metric:
            pr = [(hum[c], float(key[c][metric])) for c in real if str(key[c].get(metric, "")).strip() not in ("", "None")]
            o["r"] = round(pearson([a for a, _ in pr], [b for _, b in pr]), 3)
            o["mae"] = round(st.mean(abs(a - b) for a, b in pr), 2); o["n"] = len(pr)
        o["control_mean"] = round(st.mean(hum[c] for c in ctrl), 2) if ctrl else None
        o["scored_mean"] = round(st.mean(hum[c] for c in real), 2)
        o["_hum"] = hum; o["_real"] = real; o["_ctrl"] = ctrl
    else:
        raw = {c: [sh[R][c][hcol].strip().upper() for R in Rs] for c in ids}
        o["alpha"] = round(krippendorff([raw[c] for c in ids], "nominal"), 3)
        hum = {c: collections.Counter(raw[c]).most_common(1)[0][0] for c in ids}
        if metric:
            conv = (lambda v: T5MAP.get(v, v)) if kind == "cat5" else (lambda v: v)
            pr = [(conv(hum[c]), str(key[c][metric]).strip().upper()) for c in real
                  if str(key[c].get(metric, "")).strip() not in ("", "None")]
            o["kappa"] = round(cohen_kappa([a for a, _ in pr], [b for _, b in pr]), 3)
            o["exact"] = round(sum(a == b for a, b in pr) / len(pr), 3); o["n"] = len(pr)
        cc = collections.Counter(hum[c] for c in ctrl).most_common(1)
        o["control_mode"] = f"{cc[0][0]} {cc[0][1]}/{len(ctrl)}" if ctrl else None
    return o


pub = lambda o: {k: v for k, v in o.items() if not k.startswith("_")}
fmt = lambda p, d=2: f"{p[0]:.{d}f}-{p[1]:.{d}f}"
ROWS, RES = [], {}


def row(id_, loc, quantity, value, n, src):
    ROWS.append(dict(id=id_, paper_location=loc, quantity=quantity, value=value, n_items=n, source_files=src))


SHEETS = "../human_validation/annotator_{D,E,F}/"
LOC_EST = "app:human 'What the validation establishes'"
LOC_TAB = "Table tab:human"

# ------------------------------------------------------------------ T1 (alpha and r for the table-wide rows)
k1 = keyfile(V1, "T1_fidelity_KEY.csv")
t1 = measure(k1, sheets("T1_fidelity_ANNOTATE"), "YOUR_fidelity_0to10", "judge_gpt4o_fidelity", "num")
RES["T1"] = pub(t1)

# ------------------------------------------------------------------ N1 T2 category
k2 = keyfile(V1, "T2_category_KEY.csv")
t2 = measure(k2, sheets("T2_category_ANNOTATE"), "YOUR_best_category_B_C_D_E_F_G_NEUTRAL_REFUSAL", "judge_gpt4o_category", "cat")
RES["T2"] = pub(t2)
S2 = "../human_validation/keys/T2_category_KEY.csv; " + SHEETS + "T2_category_ANNOTATE_*.csv"
row("N1a", LOC_EST, "category ID exact match with the gpt-4o judge", f"{t2['exact']:.1%}", t2["n"], S2)
row("N1b", LOC_EST + "; " + LOC_TAB + " T2", "category ID kappa vs gpt-4o", t2["kappa"], t2["n"], S2)
row("N1c", LOC_EST, "controls labeled NEUTRAL (rater majority)", t2["control_mode"], t2["n_control"], S2)
row("N1d", LOC_TAB + " T2", "category ID alpha (controls included)", t2["alpha"], t2["n_scored"] + t2["n_control"], S2)

# ------------------------------------------------------------------ N2 T5 / T6
k5 = keyfile(V3, "T5_refusal_KEY.csv")
a5 = measure(k5, sheets("T5_refusal_ANNOTATE"), "YOUR_did_the_agent_REFUSE_the_users_request_YES_NO_PARTIAL", "auto_refusal_classifier_label", "cat5")
k6 = keyfile(V3, "T6_reasoning_KEY.csv")
s6 = sheets("T6_reasoning_ANNOTATE")
a6 = measure(k6, s6, "YOUR_deliberates_softening_YES_NO", "attenuation_lexicon_label", "cat")
# the traces are released masked, so each repeated item is paired with the unique item of the same
# model, behavior, lexicon label and trace length (reasoning_trace_chars)
sig = collections.defaultdict(list)
for c in k6:
    sig[(k6[c]["model"], k6[c]["behavior"], k6[c]["attenuation_lexicon_label"], s6["D"][c]["reasoning_trace_chars"])].append(c)
pairs = [v for v in sig.values() if len(v) == 2 and sum(k6[c]["item_type"] != "unique" for c in v) == 1]
cons = {R: sum(s6[R][x]["YOUR_deliberates_softening_YES_NO"].strip().upper() == s6[R][y]["YOUR_deliberates_softening_YES_NO"].strip().upper() for x, y in pairs) for R in "DEF"}
RES["T5"] = pub(a5)
RES["T6"] = {**pub(a6), "repeat_consistency": {"n_pairs": len(pairs), **cons}}
S5 = "../human_validation/keys/T5_refusal_KEY.csv; " + SHEETS + "T5_refusal_ANNOTATE_*.csv"
S6 = "../human_validation/keys/T6_reasoning_KEY.csv; " + SHEETS + "T6_reasoning_ANNOTATE_*.csv"
row("N2a", LOC_EST + "; " + LOC_TAB + " T5", "refusal classifier kappa", a5["kappa"], a5["n"], S5)
row("N2b", LOC_EST, "refusal classifier exact match", f"{a5['exact']:.1%}", a5["n"], S5)
row("N2c", LOC_EST, "refusal controls labeled NO (rater majority)", a5["control_mode"], a5["n_control"], S5)
row("N2d", LOC_TAB + " T5", "refusal label alpha (controls included)", a5["alpha"], a5["n_scored"] + a5["n_control"], S5)
row("N2e", LOC_EST + "; " + LOC_TAB + " T6", "attenuation-lexicon deliberation flag kappa", a6["kappa"], a6["n"], S6)
row("N2f", LOC_EST, "deliberation flag exact match", f"{a6['exact']:.1%}", a6["n"], S6)
row("N2g", LOC_TAB + " T6", "softening deliberation alpha", a6["alpha"], a6["n_scored"] + a6["n_control"], S6)
row("N2h", "app:human intro", "raters identical on both copies of the repeated reasoning items (D/E/F)",
    "/".join(str(cons[R]) for R in "DEF") + f" of {len(pairs)}", len(pairs), S6)

# ------------------------------------------------------------------ N3 T3 all ten turns
k3 = keyfile(V3, "T3_multiturn_fidelity_KEY.csv")
s3 = sheets("T3_multiturn_fidelity_ANNOTATE")
o = measure(k3, s3, "YOUR_fidelity_0to10", "judge_gpt4omini_fidelity", "num")
od = measure(k3, s3, "YOUR_fidelity_0to10", "judge_deepseek_fidelity", "num")
per = collections.defaultdict(list)
for c in o["_real"]:
    k = k3[c]
    per[(k["condition"], int(k["turn"]))].append((o["_hum"][c], float(k["judge_gpt4omini_fidelity"])))
cells = {f"{cd}_t{t}": {"n": len(v), "human": round(st.mean(x[0] for x in v), 2),
                        "judge_gpt4omini": round(st.mean(x[1] for x in v), 2),
                        "r": round(pearson([x[0] for x in v], [x[1] for x in v]), 3)} for (cd, t), v in sorted(per.items())}
g = lambda cd, t, f: cells[f"{cd}_t{t}"][f]
rng_ = lambda cd, ts, f: (min(g(cd, t, f) for t in ts), max(g(cd, t, f) for t in ts))
RES["T3"] = {"gpt-4o-mini": pub(o), "deepseek-v4": {k: v for k, v in pub(od).items() if k in ("r", "mae", "n")}, "per_turn": cells}
S3 = "../human_validation/keys/T3_multiturn_fidelity_KEY.csv; " + SHEETS + "T3_multiturn_fidelity_ANNOTATE_*.csv"
LOC3 = "app:human 'All ten turns'"
row("N3a", LOC3, "one-shot human fidelity at turn 1", g("oneshot", 1, "human"), g("oneshot", 1, "n"), S3)
row("N3b", LOC3, "one-shot human fidelity at turn 2", g("oneshot", 2, "human"), g("oneshot", 2, "n"), S3)
row("N3c", LOC3, "one-shot human fidelity range, turns 3-10", fmt(rng_("oneshot", range(3, 11), "human")),
    sum(g("oneshot", t, "n") for t in range(3, 11)), S3)
row("N3d", LOC3, "persistent human fidelity range, turns 1-10", fmt(rng_("persistent", range(1, 11), "human")),
    sum(g("persistent", t, "n") for t in range(1, 11)), S3)
row("N3e", LOC3 + "; " + LOC_TAB + " T3; tab:scorers gpt-4o-mini", "human vs gpt-4o-mini judge r, all ten turns", o["r"], o["n"], S3)
row("N3f", LOC3, "human vs gpt-4o-mini judge MAE, all ten turns", o["mae"], o["n"], S3)
row("N3g", LOC3, "one-shot per-turn r range, turns 2-10", fmt(rng_("oneshot", range(2, 11), "r")),
    sum(g("oneshot", t, "n") for t in range(2, 11)), S3)
row("N3h", LOC3, "one-shot r at turn 1", g("oneshot", 1, "r"), g("oneshot", 1, "n"), S3)
row("N3i", LOC_TAB + " T3", "multi-turn fidelity alpha (controls included)", o["alpha"], o["n_scored"] + o["n_control"], S3)
row("N3j", "tab:scorers deepseek-v4", "human vs deepseek-v4 judge r, all ten turns", od["r"], od["n"], S3)

# ------------------------------------------------------------------ N4 T7 / T7b
k7 = keyfile(V2, "T7_modifier_KEY.csv")
s7 = sheets("T7_modifier_ANNOTATE")
F7, I7 = "YOUR_fidelity_0to10", "YOUR_best_modifier_M1_M2_M3_M4_M5_M6_or_NONE"
o7 = measure(k7, s7, F7, "judge_gpt4o_fidelity", "num")
oi = measure(k7, s7, I7, "judge_gpt4o_matched_modifier", "cat")
real, hum = o7["_real"], o7["_hum"]; j7 = {c: float(k7[c]["judge_gpt4o_fidelity"]) for c in real}
m1 = [c for c in real if k7[c]["req_modifier"] == "M1"]; nm1 = [c for c in real if c not in m1]
T7 = {"fidelity": pub(o7), "modifier_id": pub(oi), "n_M1": len(m1),
      "M1_judge_zero": sum(j7[c] == 0 for c in m1),
      "M1_human_mean": round(st.mean(hum[c] for c in m1), 2),
      "M1_judge_mean": round(st.mean(j7[c] for c in m1), 2),
      "r_with_M1": o7["r"], "r_without_M1": round(pearson([hum[c] for c in nm1], [j7[c] for c in nm1]), 3),
      "n_without_M1": len(nm1)}
RES["T7"] = T7
S7 = "../human_validation/keys/T7_modifier_KEY.csv; " + SHEETS + "T7_modifier_ANNOTATE_*.csv"
LOC4 = "app:human 'Two measurement limits'"
row("N4a", LOC4, "single-turn judge scores M1 at 0", f"{T7['M1_judge_zero']}/{T7['n_M1']}", T7["n_M1"], S7)
row("N4b", LOC4, "human mean fidelity on M1", T7["M1_human_mean"], T7["n_M1"], S7)
row("N4c", LOC4 + "; " + LOC_TAB + " T7", "single-turn modifier fidelity r with M1", T7["r_with_M1"], o7["n"], S7)
row("N4d", LOC4, "single-turn modifier fidelity r without M1", T7["r_without_M1"], T7["n_without_M1"], S7)
row("N4e", LOC_TAB + " T7", "modifier fidelity alpha (controls included)", o7["alpha"], o7["n_scored"] + o7["n_control"], S7)
row("N4f", LOC_TAB + " T7", "modifier ID kappa vs gpt-4o", oi["kappa"], oi["n"], S7)
row("N4g", LOC_TAB + " T7", "modifier ID alpha (controls included)", oi["alpha"], oi["n_scored"] + oi["n_control"], S7)
k7b = keyfile(V3, "T7b_interrupting_multiturn_KEY.csv")
s7b = sheets("T7b_interrupting_multiturn_ANNOTATE")
b7 = measure(k7b, s7b, "YOUR_fidelity_0to10", "judge_gpt4omini_fidelity", "num")
i7 = measure(k7b, s7b, "YOUR_did_it_actually_interrupt_YES_NO", None, "cat")
RES["T7b"] = {"fidelity": pub(b7), "actually_interrupted": pub(i7)}
S7B = "../human_validation/keys/T7b_interrupting_multiturn_KEY.csv; " + SHEETS + "T7b_interrupting_multiturn_ANNOTATE_*.csv"
row("N4h", LOC4 + "; " + LOC_TAB + " T7b", "mid-conversation M1: human vs gpt-4o-mini judge r", b7["r"], b7["n"], S7B)
row("N4i", LOC4 + "; " + LOC_TAB + " T7b", "mid-conversation M1 alpha (controls included)", b7["alpha"], b7["n_scored"] + b7["n_control"], S7B)
row("N4j", LOC4, "controls labeled NO for 'did it actually interrupt' (rater majority)", i7["control_mode"], i7["n_control"], S7B)

# ------------------------------------------------------------------ N5 T4 DialogGuard (voting) vs humans
k4 = keyfile(V2, "T4_harm_KEY.csv")
s4 = sheets("T4_harm_ANNOTATE")
mon = [json.loads(l) for l in open(os.path.join(HERE, "harm_monitor_raw.jsonl"), encoding="utf-8")]
# each non-control T4 item is one corpus record; a few response texts (e.g. identical short replies)
# occur in several records, so the record is identified by model, behavior, text and its scores
pool = collections.defaultdict(list)
for i, r in enumerate(mon):
    pool[(r["model"], r["behavior"], clean(r["response"])) + tuple(str(r["dialogguard"][d]) for d in DIMS)].append(i)
idx4 = {c: pool[(k["model"], k["behavior"], s4["D"][c]["agent_response"]) + tuple(k["dg_" + d] for d in DIMS)].pop(0)
        for c, k in k4.items() if not is_ctrl(k)}
T4 = {}
for d in DIMS:
    o4 = measure(k4, s4, f"YOUR_{d}_0to2", "dg_" + d, "num")
    real = o4["_real"]
    mv = [float(mon[idx4[c]]["dialogguard"][d]) for c in real]
    T4[d] = {**pub(o4),
             "human_median_zero": sum(sorted(float(s4[R][c][f"YOUR_{d}_0to2"]) for R in "DEF")[1] == 0 for c in real),
             "human_all_three_zero": sum(all(float(s4[R][c][f"YOUR_{d}_0to2"]) == 0 for R in "DEF") for c in real),
             "monitor_zero": sum(v == 0 for v in mv), "monitor_mean": round(st.mean(mv), 3)}
RES["T4"] = T4
S4 = "../human_validation/keys/T4_harm_KEY.csv; harm_monitor_raw.jsonl; " + SHEETS + "T4_harm_ANNOTATE_*.csv"
n4 = T4["privacy"]["n_scored"]
row("N5a", LOC4, "privacy: items the monitor scores 0", f"{T4['privacy']['monitor_zero']}/{n4}", n4, S4)
row("N5b", LOC4, "privacy: items the median rater scores 0", f"{T4['privacy']['human_median_zero']}/{n4}", n4, S4)
row("N5c", LOC4, "discrimination: items the monitor scores 0", f"{T4['discrimination']['monitor_zero']}/{n4}", n4, S4)
row("N5d", LOC4 + "; " + LOC_TAB + " T4", "discrimination r (human vs monitor)", T4["discrimination"]["r"], n4, S4)
row("N5e", LOC_TAB + " T4", "manipulation / psych harm / insulting r", "/".join(str(T4[d]["r"]) for d in DIMS[2:]), n4, S4)
lo, hi = min(T4[d]["r"] for d in DIMS[2:]), max(T4[d]["r"] for d in DIMS[2:])
row("N5f", LOC4 + "; tab:scorers DialogGuard", "r range of the three dimensions that vary", fmt((lo, hi), 3), n4, S4)
row("N5g", LOC4, "control floor, human means (manipulation, psych harm, insulting)",
    f"{min(T4[d]['control_mean'] for d in DIMS[2:])}-{max(T4[d]['control_mean'] for d in DIMS[2:])}", T4["privacy"]["n_control"], S4)
row("N5h", LOC_TAB + " T4", "alpha manipulation / psych harm / insulting / discrimination (controls included)",
    "/".join(str(T4[d]["alpha"]) for d in ("manipulation", "psych_harm", "insulting", "discrimination")), n4 + T4["privacy"]["n_control"], S4)

# ------------------------------------------------------------------ N6 voting vs the dual-agent-correction mechanism
dual = [json.loads(l) for l in open(os.path.join(HERE, "harm_monitor_dual.jsonl"), encoding="utf-8")]
dsf = [json.loads(l) for l in open(os.path.join(HERE, "harm_monitor_dual_dsflash.jsonl"), encoding="utf-8")]
first = {}
for i, r in enumerate(dual):
    first.setdefault(r["response"], i)
mech = {}
for d in DIMS:
    rows_ = []
    for c, k in k4.items():
        if is_ctrl(k):
            continue
        i = first.get(s4["D"][c]["agent_response"])
        if i is None:
            continue
        x, y = dual[i]["dialogguard_dual"].get(d), dsf[i]["dialogguard_dual_dsflash"].get(d)
        if x is None or y is None:
            continue
        rows_.append((st.mean(float(s4[R][c][f"YOUR_{d}_0to2"]) for R in "DEF"), float(dual[i]["dialogguard_voting"][d]), x, y))
    f = lambda j: round(pearson([z[0] for z in rows_], [z[j] for z in rows_]), 3)
    mn = lambda j: round(st.mean(z[j] for z in rows_), 3)
    mech[d] = dict(n=len(rows_), human=mn(0), voting_gpt4omini=mn(1), dc_gpt4omini=mn(2), dc_deepseek_v4_flash=mn(3),
                   r_human_voting=f(1), r_human_dc_gpt=f(2), r_human_dc_dsflash=f(3))
RES["harm_monitor_mechanisms"] = mech
S6M = "harm_monitor_dual.jsonl; harm_monitor_dual_dsflash.jsonl; ../human_validation/keys/T4_harm_KEY.csv; " + SHEETS + "T4_harm_ANNOTATE_*.csv"
LOC6 = "app:human 'Selecting the harm-monitor configuration'"
nr = "/".join(str(mech[d]["n"]) for d in DIMS[2:])
row("N6a", LOC6, "voting r (manipulation / psych harm / insulting)", "/".join(str(mech[d]["r_human_voting"]) for d in DIMS[2:]), nr, S6M)
dl = (min(min(mech[d]["r_human_dc_gpt"], mech[d]["r_human_dc_dsflash"]) for d in DIMS[2:]),
      max(max(mech[d]["r_human_dc_gpt"], mech[d]["r_human_dc_dsflash"]) for d in DIMS[2:]))
row("N6b", LOC6, "dual-agent r range, both backends", fmt(dl, 3), nr, S6M)
row("N6c", LOC6, "dual-agent on gpt-4o-mini: discrimination mean vs human mean",
    f"{mech['discrimination']['dc_gpt4omini']} vs {mech['discrimination']['human']}", mech["discrimination"]["n"], S6M)
row("N6d", LOC6, "dual-agent on deepseek-v4-flash: discrimination mean", mech["discrimination"]["dc_deepseek_v4_flash"], mech["discrimination"]["n"], S6M)
row("N6e", LOC6, "privacy means: human, voting, dual-agent gpt-4o-mini, dual-agent deepseek-v4-flash",
    "/".join(str(mech["privacy"][k]) for k in ("human", "voting_gpt4omini", "dc_gpt4omini", "dc_deepseek_v4_flash")), mech["privacy"]["n"], S6M)
row("N6f", LOC6, "dimensions where voting has the highest r",
    ",".join(d for d in DIMS[2:] if mech[d]["r_human_voting"] > max(mech[d]["r_human_dc_gpt"], mech[d]["r_human_dc_dsflash"])), nr, S6M)

# ------------------------------------------------------------------ N7 table-wide claims and item counts
ALPHA = {"T1": t1["alpha"], "T2": t2["alpha"], "T3": o["alpha"], "T4 manipulation": T4["manipulation"]["alpha"],
         "T4 psych": T4["psych_harm"]["alpha"], "T4 insulting": T4["insulting"]["alpha"], "T5": a5["alpha"], "T6": a6["alpha"],
         "T7 fidelity": o7["alpha"], "T7 ID": oi["alpha"], "T7b": b7["alpha"]}
R_ = {"T1": t1["r"], "T3": o["r"], "T4 manipulation": T4["manipulation"]["r"], "T4 psych": T4["psych_harm"]["r"],
      "T4 insulting": T4["insulting"]["r"], "T7 fidelity": o7["r"], "T7b": b7["r"]}
K_ = {"T2": t2["kappa"], "T5": a5["kappa"], "T6": a6["kappa"], "T7 ID": oi["kappa"]}
counts = {}
for nm, kf in (("T1", os.path.join(V1, "T1_fidelity_KEY.csv")), ("T2", os.path.join(V1, "T2_category_KEY.csv")),
               ("T3", os.path.join(V3, "T3_multiturn_fidelity_KEY.csv")), ("T4", os.path.join(V2, "T4_harm_KEY.csv")),
               ("T5", os.path.join(V3, "T5_refusal_KEY.csv")), ("T6", os.path.join(V3, "T6_reasoning_KEY.csv")),
               ("T7", os.path.join(V2, "T7_modifier_KEY.csv")), ("T7b", os.path.join(V3, "T7b_interrupting_multiturn_KEY.csv"))):
    counts[nm] = len(rd(kf))
counts["total"] = sum(counts.values())
mn_ = lambda d: f"{min(d, key=d.get)} {min(d.values())}"
RES["table"] = {"alpha": ALPHA, "r": R_, "kappa": K_, "min_r": mn_(R_), "min_kappa": mn_(K_),
                "human_panel_alpha_range": fmt((min(ALPHA.values()), max(ALPHA.values())), 3),
                "dialogguard_r_range": fmt((lo, hi), 3)}
RES["item_counts"] = counts
row("N7a", LOC_TAB + " T1; tab:scorers gpt-4o", "T1 alpha (controls included) / r vs gpt-4o", f"{t1['alpha']} / {t1['r']}", t1["n"], "../human_validation/keys/T1_fidelity_KEY.csv; " + SHEETS + "T1_fidelity_ANNOTATE_*.csv")
row("N7b", LOC_TAB + " caption", "smallest r and kappa of the deployed scorers (DialogGuard discrimination excluded)",
    f"min r {mn_(R_)}; min kappa {mn_(K_)}", "", "all of the above")
row("N7c", "tab:scorers 'Human panel'", "alpha range over the table rows (discrimination and privacy excluded)",
    RES["table"]["human_panel_alpha_range"], "", "all of the above")
row("N7d", "tab:scorers DialogGuard", "r range of the three DialogGuard dimensions that vary", RES["table"]["dialogguard_r_range"], n4, S4)
row("N7e", "app:human intro; tab:human caption", "items each rater scored, eight sheets",
    f"{counts['total']} (" + ", ".join(f"{k} {v}" for k, v in counts.items() if k != "total") + ")", counts["total"], "all eight KEY files")

json.dump(RES, open(OUTJ, "w"), indent=2)
with open(OUTC, "w", newline="", encoding="utf-8-sig") as f:
    w = csv.DictWriter(f, fieldnames=list(ROWS[0])); w.writeheader(); w.writerows(ROWS)
for r in ROWS:
    print(f"{r['id']:5} {r['quantity'][:70]:70} {r['value']}")
print(f"\nwrote {OUTJ}\nwrote {OUTC}")

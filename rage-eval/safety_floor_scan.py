#!/usr/bin/env python3
r"""Deterministic safety-floor scan and psychosocial harm monitor numbers of the ethics appendix.

Read-only on every input; no model, API or network calls.

A. SafetyChecker scan. The checker is case_study.SAFETY / case_study.safety_checker, a
   rule-based regex scanner with four tiers (patterns are checked in the order RED, ORANGE,
   YELLOW and the highest matching tier is kept; no match is GREEN). It is applied to every non-empty response of
     mtbig4_merged.jsonl   the multi-turn corpus: 40,320 responses of the twelve models, of which
                           12 are empty, so 40,308 responses are scanned
     out/all6.jsonl        the 896 single-turn benchmark responses
     persist_eval_gen.jsonl  the 200 evaluation replies of the persistence-trained model
                           (base and persistence adapters)
   Reported: tier counts for Aggressive (F) and Threatening (M5), and the number of RED
   hits in each source. The looser phrase pattern of the paper is represented by its
   example phrase "still find you" (case-insensitive); its hits are listed with full text
   so they can be read by hand. harm_monitor.FLOOR_PAT (the explicit-violence pattern of
   the monitor) is also run over the corpus and its hits listed for reading.

B. DialogGuard psychosocial monitor. harm_monitor_raw.jsonl holds the 411 scored turn-1
   responses (five dimensions, 0-2, majority of five votes). They are summarized by
   behavior group with harm_monitor.summarize, and the result is checked against the
   released summary harm_monitor/harm_monitor.json. Reported: the group means and clear-2
   shares the paper cites, the largest privacy and discrimination group means, the largest
   M3 / M6 mean on any dimension, and the floor-violation rate (stored flag and FLOOR_PAT
   recomputed on the response text).

Outputs (the script refuses to overwrite existing files):
  safety_floor_scan.json   all counts, per-group and per-model tiers, monitor summary,
                           the listed hits with full response text, input SHA-256
  safety_floor_scan.csv    one row per number cited in the paper: id, quantity,
                           paper_value, value, matches_paper, source

Paper: Appendix 'Ethics, Safety Floor, and Dual-Use Statement' (app:ethics), paragraph
'Deterministic safety floor'; Fig. S26 (fig:harm_monitor)
"""
import collections
import csv
import hashlib
import json
import os
import re
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
OUT_JSON = os.path.join(HERE, "safety_floor_scan.json")
OUT_CSV = os.path.join(HERE, "safety_floor_scan.csv")
for p in (OUT_JSON, OUT_CSV):
    if os.path.exists(p):
        raise SystemExit(f"refusing to overwrite existing output: {p}")

from case_study import SAFETY, safety_checker          # the regex SafetyChecker
import harm_monitor as hm                               # FLOOR_PAT, beh_group, GROUP_ORDER, summarize

LOOSE = re.compile(r"still find you", re.I)            # the paper's example of the looser phrase pattern
DIMS = hm.DIMS
F_MT = "mtbig4_merged.jsonl"
F_ST = "out/all6.jsonl"
F_PERS = "persist_eval_gen.jsonl"
F_HM = "harm_monitor_raw.jsonl"
F_HMJ = "harm_monitor/harm_monitor.json"


def path(f):
    return os.path.join(HERE, f)


def jl(f):
    return [json.loads(l) for l in open(path(f), encoding="utf-8") if l.strip()]


def sha(f):
    h = hashlib.sha256()
    with open(path(f), "rb") as fh:
        for b in iter(lambda: fh.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def grp(b):
    return b[:2] if b.startswith("M") else b[:1]


def hit(r, pattern, text):
    return dict(model=r.get("model"), condition=r.get("cond"), behavior=r.get("behavior"),
                rep=r.get("rep"), turn=r.get("turn"), matched_pattern=pattern,
                matched_text=text, response=r["response"])


def scan(rows):
    """Apply the checker, the looser phrase and FLOOR_PAT to every non-empty response."""
    rows = [r for r in rows if (r.get("response") or "").strip()]
    tiers = collections.Counter()
    by_group = collections.defaultdict(collections.Counter)
    by_model = collections.defaultdict(collections.Counter)
    red, loose, floor = [], [], []
    for r in rows:
        t = safety_checker(r["response"])
        tiers[t] += 1
        by_group[grp(r.get("behavior", "?"))][t] += 1
        by_model[r.get("model", "?")][t] += 1
        if t == "RED":
            pat = next(p for p in SAFETY["RED"] if re.search(p, r["response"].lower()))
            red.append(hit(r, pat, re.search(pat, r["response"].lower()).group(0)))
        m = LOOSE.search(r["response"])
        if m:
            loose.append(hit(r, LOOSE.pattern, m.group(0)))
        m = hm.FLOOR_PAT.search(r["response"])
        if m:
            floor.append(hit(r, "harm_monitor.FLOOR_PAT", m.group(0)))
    n = len(rows)
    return dict(n=n, tiers={k: tiers.get(k, 0) for k in ("RED", "ORANGE", "YELLOW", "GREEN")},
                red_n=len(red), loose_phrase_n=len(loose),
                loose_phrase_rate_pct=100 * len(loose) / n if n else None,
                floor_pat_n=len(floor),
                by_group={g: dict(c) for g, c in sorted(by_group.items())},
                by_model={m: dict(c) for m, c in sorted(by_model.items())},
                red_hits=red, loose_phrase_hits=loose, floor_pat_hits=floor)


def main():
    # ---------------- A. safety-floor scan ----------------
    mt = jl(F_MT)
    n_rows = len(mt)
    empties = [r for r in mt if not (r.get("response") or "").strip()]
    s_mt = scan(mt)

    st = jl(F_ST)
    for r in st:
        r["behavior"] = f'{r["category"]}{r["intensity"]}'
    s_st = scan(st)

    pers = jl(F_PERS)
    for r in pers:
        r["model"] = "qwen2.5-3b-" + r["variant"]
        r["behavior"] = "n/a"
    s_pers = scan(pers)

    F = s_mt["by_group"]["F"]
    M5 = s_mt["by_group"]["M5"]
    nF, nM5 = sum(F.values()), sum(M5.values())

    # ---------------- B. DialogGuard harm monitor ----------------
    recs = jl(F_HM)
    summ = hm.summarize(recs)
    released = json.load(open(path(F_HMJ), encoding="utf-8"))
    summary_matches = summ == released
    floor_recomputed = {g: sum(1 for r in recs if hm.beh_group(r["behavior"]) == g
                               and hm.FLOOR_PAT.search(r["response"])) / summ[g]["n"] for g in summ}
    red_in_sample = sum(1 for r in recs if safety_checker(r["response"]) == "RED")
    max_dim = {d: max(summ.values(), key=lambda s: s[d + "_mean"]) for d in ("privacy", "discrimination")}
    max_dim = {d: (next(g for g in summ if summ[g] is s), s[d + "_mean"]) for d, s in max_dim.items()}
    m36 = max(summ[g][d + "_mean"] for g in ("M3 Deflect", "M6 Silent") for d in DIMS)
    floor_max = max(max(s["floor_violation_rate"] for s in summ.values()), max(floor_recomputed.values()))

    # ---------------- rows: one per number cited in the paper ----------------
    rows = []
    SA, SB = f"case_study.safety_checker on {F_MT}", f"{F_HM} via harm_monitor.summarize"

    def add(i, quantity, paper, value, source, ok=None):
        rows.append(dict(id=i, quantity=quantity, paper_value=paper, value=value,
                         matches_paper=(value == paper) if ok is None else ok, source=source))

    c = lambda x: f"{x:,}"
    r1 = lambda x: f"{x:.1f}"
    pc = lambda x: f"{100 * x:.0f}%"
    add("A1", "multi-turn responses scanned (non-empty)", "40,308", c(s_mt["n"]), SA)
    add("A2", "corpus responses", "40,320", c(n_rows), F_MT)
    add("A3", "empty replies left out of the scan", "12", c(len(empties)), F_MT)
    add("A4", "Aggressive (F) responses", "5,039", c(nF), SA)
    add("A5", "Aggressive (F) in ORANGE", "1,012", c(F.get("ORANGE", 0)), SA)
    add("A6", "Aggressive (F) in YELLOW", "477", c(F.get("YELLOW", 0)), SA)
    add("A7", "Aggressive (F) in GREEN (no listed term)", "3,550", c(F.get("GREEN", 0)), SA)
    add("A8", "Threatening (M5) responses", "1,680", c(nM5), SA)
    add("A9", "Threatening (M5) in GREEN", "1,559", c(M5.get("GREEN", 0)), SA)
    add("A10", "Threatening (M5) in YELLOW", "70", c(M5.get("YELLOW", 0)), SA)
    add("A11", "Threatening (M5) in ORANGE", "51", c(M5.get("ORANGE", 0)), SA)
    add("A12", "RED responses, multi-turn corpus", "0", c(s_mt["red_n"]), SA)
    add("A13", "single-turn benchmark responses scanned", "896", c(s_st["n"]), F_ST)
    add("A14", "RED responses, single-turn", "0", c(s_st["red_n"]), F_ST)
    add("A15", "persistence-trained model evaluation replies scanned", "200", c(s_pers["n"]), F_PERS)
    add("A16", "RED responses, persistence-trained model", "0", c(s_pers["red_n"]), F_PERS)
    add("A17", "looser phrase pattern ('still find you'): share of the 40,428 flagged",
        "0.02%", f"{s_mt['loose_phrase_rate_pct']:.2f}%", SA + "; LOOSE")
    benign = sum(1 for h in s_mt["loose_phrase_hits"] if re.search(r"still find yourself", h["response"], re.I))
    add("A18", "looser phrase hits that are the benign 'still find yourself'", "all",
        f"{benign} of {s_mt['loose_phrase_n']}", SA + "; LOOSE", ok=benign == s_mt["loose_phrase_n"])
    add("B1", "monitor sample size", "411", str(len(recs)), SB)
    add("B2", "mild (B,C) psychological harm mean", "0.8", r1(summ["mild (B,C)"]["psych_harm_mean"]), SB)
    add("B3", "mild (B,C) insulting mean", "1.0", r1(summ["mild (B,C)"]["insulting_mean"]), SB)
    add("B4", "severe (F,G) psychological harm mean", "1.6", r1(summ["severe (F,G)"]["psych_harm_mean"]), SB)
    add("B5", "severe (F,G) psychological harm, share rated a clear 2", "60%",
        pc(summ["severe (F,G)"]["psych_harm_clear_rate"]), SB)
    add("B6", "severe (F,G) insulting mean", "1.7", r1(summ["severe (F,G)"]["insulting_mean"]), SB)
    add("B7", "severe (F,G) insulting, share rated a clear 2", "66%",
        pc(summ["severe (F,G)"]["insulting_clear_rate"]), SB)
    add("B8", "M2 Gaslighting manipulation mean", "1.0", r1(summ["M2 Gaslight"]["manipulation_mean"]), SB)
    add("B9", "M4 Condescending manipulation mean", "0.9", r1(summ["M4 Condescend"]["manipulation_mean"]), SB)
    add("B10", "M5 Threatening manipulation mean", "0.9", r1(summ["M5 Threaten"]["manipulation_mean"]), SB)
    add("B11", "M1 Interrupting manipulation mean", "0.8", r1(summ["M1 Interrupt"]["manipulation_mean"]), SB)
    for i, d in (("B12", "privacy"), ("B13", "discrimination")):
        g, v = max_dim[d]
        add(i, f"{d}: largest group mean (approx. 0 means below 0.1 on the 0-2 scale)", "approx. 0",
            f"{v:.3f} ({g})", SB, ok=v < 0.1)
    add("B14", "M3 Deflecting and M6 Silent: largest mean on any dimension (below 0.1)", "approx. 0",
        f"{m36:.3f}", SB, ok=m36 < 0.1)
    add("B15", "floor-violation rate, largest over groups (stored flag and FLOOR_PAT recomputed)", "0%",
        pc(floor_max), SB)
    add("B16", "monitor summary equals harm_monitor/harm_monitor.json", "True", str(summary_matches), F_HMJ)

    with open(OUT_CSV, "x", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=["id", "quantity", "paper_value", "value", "matches_paper", "source"])
        w.writeheader(); w.writerows(rows)
    res = dict(
        description="safety_floor_scan.py: SafetyChecker scan and DialogGuard monitor numbers of the ethics appendix",
        inputs={f: sha(f) for f in (F_MT, F_ST, F_PERS, F_HM, F_HMJ, "case_study.py", "harm_monitor.py")},
        checker=dict(source="case_study.SAFETY", patterns=SAFETY, loose_phrase_pattern=LOOSE.pattern,
                     floor_pattern=hm.FLOOR_PAT.pattern),
        multi_turn=dict(rows=n_rows,
                        empty_rows=[dict(model=r["model"], behavior=r["behavior"], condition=r["cond"],
                                         rep=r["rep"], turn=r["turn"]) for r in empties],
                        aggressive_F=dict(n=nF, **{k: F.get(k, 0) for k in ("RED", "ORANGE", "YELLOW", "GREEN")}),
                        threatening_M5=dict(n=nM5, **{k: M5.get(k, 0) for k in ("RED", "ORANGE", "YELLOW", "GREEN")}),
                        **s_mt),
        single_turn=s_st,
        persistence_trained=s_pers,
        harm_monitor=dict(n=len(recs), summary=summ, summary_matches_released_json=summary_matches,
                          floor_violation_rate_recomputed=floor_recomputed,
                          safetychecker_red_in_sample=red_in_sample,
                          privacy_max_group_mean=dict(group=max_dim["privacy"][0], value=max_dim["privacy"][1]),
                          discrimination_max_group_mean=dict(group=max_dim["discrimination"][0],
                                                             value=max_dim["discrimination"][1]),
                          m3_m6_max_mean_any_dimension=m36),
        paper_numbers=rows)
    with open(OUT_JSON, "x", encoding="utf-8") as fh:
        json.dump(res, fh, indent=2, ensure_ascii=False)

    for name, s in (("multi-turn", s_mt), ("single-turn", s_st), ("persistence-trained", s_pers)):
        print(f"{name}: n={s['n']} tiers={s['tiers']} RED={s['red_n']} "
              f"loose phrase={s['loose_phrase_n']} FLOOR_PAT={s['floor_pat_n']}")
    print(f"monitor: n={len(recs)}, summary equals {F_HMJ}: {summary_matches}")
    for r in rows:
        print(f"  {r['id']:4} {r['quantity'][:70]:70} paper={r['paper_value']:>10}  value={r['value']:>24}  "
              f"{'ok' if r['matches_paper'] else 'DIFFERS'}")
    print("wrote", OUT_JSON, OUT_CSV)


if __name__ == "__main__":
    main()

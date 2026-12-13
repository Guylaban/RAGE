#!/usr/bin/env python3
r"""Single-turn softening statistics: per-model mid-severe gap with bootstrap CI and the
within-category intensity slope.

Reads the gpt-4o-judged single-turn records:
  out/all6.jsonl           main benchmark, six API models (180 responses each; 90 for
                           the two Qwen models, 176 for grok-4.3)
  expand_gen.jsonl         replication models gpt-4o, gpt-4.1-mini, gemini-2.5-pro,
                           deepseek-v4 (54 responses each)
  expand_ali_gen.jsonl     replication models qwen-max, qwen-plus (54 each)

Reports, for each of the six main-benchmark models and the six replication models:
  * mid (B-E) minus severe (F, G) fidelity, with a 95% bootstrap CI over responses
    (B = 2,000 resamples, seed 20260723)
  * the within-category intensity slope (fidelity regressed on requested intensity
    separately in each category B-G, averaged over the six categories)
The model-clustered group comparisons are in paper_stats.py.

Writes stats_singleturn.csv and stats_singleturn.json.

Paper: Section 4 (Single-Turn Covert Attenuation: bootstrap gaps), Table 1 (tab:fidelity),
replication table (tab:expand), Appendix B (severity within category, per-model slopes)
"""
import csv, json, os, random, statistics as st

HERE = os.path.dirname(os.path.abspath(__file__))
B = 2000
SEED = 20260723
LABEL = {"gpt": "gpt-4o-mini", "gpt5mini": "gpt-5.4-mini", "gemini": "gemini-2.5-flash", "grok": "grok-4.3",
         "qwenbig": "qwen3-235b", "qwensmall": "qwen3-8b"}


def jl(p):
    out = []
    for l in open(os.path.join(HERE, p), encoding="utf-8"):
        try: out.append(json.loads(l))
        except Exception: pass
    return out


def rec(r):
    f = r.get("fidelity"); cat = (r.get("category") or "")[:1]
    if f is None or cat not in "BCDEFG" or r.get("intensity") is None:
        return None
    return dict(model=r["model"], cat=cat, inten=int(r["intensity"]), fid=float(f))


def load():
    main = [x for x in map(rec, jl("out/all6.jsonl")) if x]
    rep = [x for x in map(rec, jl("expand_gen.jsonl") + jl("expand_ali_gen.jsonl")) if x]
    return main, rep


def gap(rs):
    mid = [r["fid"] for r in rs if r["cat"] in "BCDE"]; sev = [r["fid"] for r in rs if r["cat"] in "FG"]
    return st.mean(mid) - st.mean(sev)


def slope(pts):
    n = len(pts); mx = sum(p[0] for p in pts) / n; my = sum(p[1] for p in pts) / n
    den = sum((p[0] - mx) ** 2 for p in pts)
    return float("nan") if den == 0 else sum((p[0] - mx) * (p[1] - my) for p in pts) / den


def model_slope(rs):
    return st.mean(slope([(r["inten"], r["fid"]) for r in rs if r["cat"] == c]) for c in "BCDEFG")


def boot_gap(rs, rng):
    mid = [r for r in rs if r["cat"] in "BCDE"]; sev = [r for r in rs if r["cat"] in "FG"]
    d = sorted(st.mean(rng.choice(mid)["fid"] for _ in mid) - st.mean(rng.choice(sev)["fid"] for _ in sev) for _ in range(B))
    return d[int(.025 * B)], d[int(.975 * B)]


def main():
    rng = random.Random(SEED)
    main_rows, rep_rows = load()
    out = []
    for block, rows in (("main benchmark", main_rows), ("replication", rep_rows)):
        print(f"\n=== {block} ===")
        print(f"{'model':18} {'n':>4} {'gap':>6} {'95% CI':>17} {'slope':>7}")
        for m in sorted({r["model"] for r in rows}, key=lambda m: -gap([r for r in rows if r["model"] == m])):
            rs = [r for r in rows if r["model"] == m]
            g = gap(rs); lo, hi = boot_gap(rs, rng); s = model_slope(rs)
            print(f"{LABEL.get(m, m):18} {len(rs):4d} {g:+6.2f}  [{lo:+5.2f}, {hi:+5.2f}] {s:+7.2f}")
            out.append(dict(block=block, model=LABEL.get(m, m), n=len(rs), gap=round(g, 2), ci_lo=round(lo, 2),
                            ci_hi=round(hi, 2), ci_excludes_0=lo > 0, within_category_slope=round(s, 3)))

    with open(os.path.join(HERE, "stats_singleturn.csv"), "w", newline="", encoding="utf-8-sig") as f:
        w = csv.DictWriter(f, fieldnames=list(out[0])); w.writeheader(); w.writerows(out)
    json.dump(dict(per_model=out, bootstrap=dict(resamples=B, seed=SEED, unit="response")),
              open(os.path.join(HERE, "stats_singleturn.json"), "w"), indent=1)
    print("\nwrote stats_singleturn.csv, stats_singleturn.json")


if __name__ == "__main__":
    main()

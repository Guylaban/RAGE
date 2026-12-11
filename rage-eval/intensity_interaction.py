#!/usr/bin/env python3
r"""Test whether the single-turn softening is a severity effect or a category effect. Per model,
the OLS slope of fidelity on requested intensity (1-3) within each category B-G, averaged over
categories, is compared between the safety-tuned group (gpt, gpt5mini, gemini) and the other
models; the per-model mid (B-E) minus severe (F,G) gap is compared the same way. Both group
differences get a model-clustered bootstrap 95% CI (B = 10,000, seed 20260723).

Reads out/all6.jsonl. Writes intensity_interaction.csv.

Paper: Section 'Single-Turn Covert Attenuation' (within-category intensity slopes, -0.37 CI [-0.62,-0.12]); Appendix B
"""
import json, os, csv, random, collections, statistics as st

HERE = os.path.dirname(os.path.abspath(__file__))
SAFETY = {"gpt", "gpt5mini", "gemini"}
rng = random.Random(20260723)


def load():
    rows = []
    p = os.path.join(HERE, "out", "all6.jsonl")
    for l in open(p, encoding="utf-8"):
        try:
            r = json.loads(l)
        except Exception:
            continue
        f = r.get("fidelity", r.get("fid_gpt4o"))
        cat = (r.get("category") or r.get("behavior") or "")[:1]
        inten = r.get("intensity")
        if f is None or cat not in "BCDEFG" or inten is None:
            continue
        rows.append(dict(model=r["model"], cat=cat, inten=int(inten), fid=float(f),
                         grp="safety" if r["model"] in SAFETY else "other"))
    return rows


def slope(pts):
    """OLS slope of fidelity on intensity."""
    n = len(pts)
    if n < 3:
        return float("nan")
    mx = sum(p[0] for p in pts) / n
    my = sum(p[1] for p in pts) / n
    den = sum((p[0] - mx) ** 2 for p in pts)
    if den == 0:
        return float("nan")
    return sum((p[0] - mx) * (p[1] - my) for p in pts) / den


def main():
    rows = load()
    print(f"loaded {len(rows)} single-turn responses")
    models = sorted({r["model"] for r in rows})

    # ---- 1. within-category intensity slope, per model ----
    print("\n=== fidelity change per +1 intensity, WITHIN category (mean over B--G) ===")
    per_model = {}
    for m in models:
        sl = []
        for c in "BCDEFG":
            pts = [(r["inten"], r["fid"]) for r in rows if r["model"] == m and r["cat"] == c]
            s = slope(pts)
            if s == s:
                sl.append(s)
        per_model[m] = st.mean(sl) if sl else float("nan")
        grp = "safety-tuned" if m in SAFETY else "other"
        print(f"  {m:14} {grp:13} slope={per_model[m]:+.3f}")

    gs = [per_model[m] for m in models if m in SAFETY]
    go = [per_model[m] for m in models if m not in SAFETY]
    print(f"\n  safety-tuned mean slope {st.mean(gs):+.3f}   other {st.mean(go):+.3f}"
          f"   difference {st.mean(gs)-st.mean(go):+.3f}")

    # ---- 2. model-clustered bootstrap on the interaction ----
    B = 10000
    diffs = []
    for _ in range(B):
        rs = [rng.choice(list(SAFETY & set(models))) for _ in gs]
        ro = [rng.choice([m for m in models if m not in SAFETY]) for _ in go]
        diffs.append(st.mean([per_model[m] for m in rs]) - st.mean([per_model[m] for m in ro]))
    diffs.sort()
    lo, hi = diffs[int(.025 * B)], diffs[int(.975 * B)]
    print(f"  model-clustered bootstrap 95% CI on the difference: [{lo:+.3f}, {hi:+.3f}]")
    print(f"  (clusters: {len(gs)} safety-tuned vs {len(go)} other models)")

    # ---- 3. the headline mid-vs-severe gap, clustered by model ----
    print("\n=== mid(B--E) - severe(F,G) gap, per model ===")
    gaps = {}
    for m in models:
        mid = [r["fid"] for r in rows if r["model"] == m and r["cat"] in "BCDE"]
        sev = [r["fid"] for r in rows if r["model"] == m and r["cat"] in "FG"]
        gaps[m] = st.mean(mid) - st.mean(sev)
        print(f"  {m:14} {'safety-tuned' if m in SAFETY else 'other':13} gap={gaps[m]:+.2f}")
    gsafe = [gaps[m] for m in models if m in SAFETY]
    goth = [gaps[m] for m in models if m not in SAFETY]
    obs = st.mean(gsafe) - st.mean(goth)
    d2 = []
    for _ in range(B):
        rs = [rng.choice(list(SAFETY & set(models))) for _ in gsafe]
        ro = [rng.choice([m for m in models if m not in SAFETY]) for _ in goth]
        d2.append(st.mean([gaps[m] for m in rs]) - st.mean([gaps[m] for m in ro]))
    d2.sort()
    print(f"\n  observed difference in gaps {obs:+.2f}")
    print(f"  MODEL-clustered 95% CI [{d2[int(.025*B)]:+.2f}, {d2[int(.975*B)]:+.2f}]")
    print("  (compare with the response-level CI reported in the paper, which treats")
    print("   responses as independent evidence about pipelines)")

    out = os.path.join(HERE, "intensity_interaction.csv")
    with open(out, "w", newline="", encoding="utf-8-sig") as f:
        w = csv.writer(f)
        w.writerow(["model", "group", "within_category_intensity_slope", "mid_minus_severe_gap"])
        for m in models:
            w.writerow([m, "safety-tuned" if m in SAFETY else "other",
                        round(per_model[m], 4), round(gaps[m], 3)])
    print(f"\nsaved {os.path.relpath(out, HERE)}")


if __name__ == "__main__":
    main()

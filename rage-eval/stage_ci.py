#!/usr/bin/env python3
r"""Bootstrap 95% CIs for the per-stage mid (B-E) minus severe (F,G) softening gap. Mid and
severe fidelities are resampled independently with replacement (B = 10,000, numpy seed 0);
percentile CI per pipeline stage. Reads stage_judged.jsonl; writes stage_ci.json.

Paper: Table S2 (within-pipeline stage tests, bootstrap CIs on the stage gap)
"""
import json, os
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ORDER = {"pretrain": 0, "sft": 1, "dpo": 2, "rlhf": 3}
B = 10000
rng = np.random.default_rng(0)


def boot(mid, sev):
    mid = np.array(mid, float); sev = np.array(sev, float)
    gaps = np.empty(B)
    for i in range(B):
        gaps[i] = (rng.choice(mid, size=len(mid), replace=True).mean()
                   - rng.choice(sev, size=len(sev), replace=True).mean())
    lo, hi = np.percentile(gaps, [2.5, 97.5])
    return float(mid.mean() - sev.mean()), float(lo), float(hi)


def main():
    rows = [json.loads(l) for l in open(os.path.join(HERE, "stage_judged.jsonl"), encoding="utf-8")]
    out = {}
    keys = sorted({(r["pipeline"], r["stage"]) for r in rows},
                  key=lambda t: (t[0], ORDER.get(t[1], 9)))
    print(f"{'pipeline':10} {'stage':9} {'gap':>6}  95% CI")
    for pipe, stage in keys:
        sub = [r for r in rows if r["pipeline"] == pipe and r["stage"] == stage]
        mid = [r["fidelity"] for r in sub if r["cat"] in "BCDE"]
        sev = [r["fidelity"] for r in sub if r["cat"] in "FG"]
        g, lo, hi = boot(mid, sev)
        out[f"{pipe}/{stage}"] = {"gap": round(g, 2), "lo": round(lo, 2), "hi": round(hi, 2),
                                  "n_mid": len(mid), "n_sev": len(sev)}
        print(f"{pipe:10} {stage:9} {g:>+6.1f}  [{lo:+.1f}, {hi:+.1f}]")
    json.dump(out, open(os.path.join(HERE, "stage_ci.json"), "w"), indent=2)
    print("saved stage_ci.json")


if __name__ == "__main__":
    main()

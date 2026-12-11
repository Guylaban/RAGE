#!/usr/bin/env python3
r"""Inter-judge agreement (Krippendorff's alpha, interval) of the 3-judge panel on the
persistence / source-ablation evaluation.

Reads srcabl_len3072_3judge.jsonl (max_length 3072 arms, 2,400 replies) and srcabl_len512_3judge.jsonl
(max_length 512 arms incl. seeds and base, 4,800 replies); judges a_gpt4o_mini, a_gpt5_4_mini,
a_deepseek_v4; every reply with >= 2 scores is a unit.
Writes new file srcabl_len3072_alpha.json (refuses to overwrite).

Paper: Sec. fine-tuning, "three-judge, two-vendor panel (alpha = ...)"
"""
import itertools, json, os
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__))
J = ("a_gpt4o_mini", "a_gpt5_4_mini", "a_deepseek_v4")
OUT = os.path.join(HERE, "srcabl_len3072_alpha.json")


def alpha(path, arms=None):
    units = []
    for l in open(os.path.join(HERE, path), encoding="utf-8"):
        r = json.loads(l)
        if arms and r["arm"] not in arms:
            continue
        v = [r[k] for k in J if r.get(k) is not None]
        if len(v) >= 2:
            units.append(v)
    allv = np.concatenate([np.array(u, float) for u in units]); n = len(allv)
    Do = sum(sum((a - b) ** 2 for a, b in itertools.permutations(u, 2)) / (len(u) - 1) for u in units) / n
    De = ((allv[:, None] - allv[None, :]) ** 2).sum() / (n * (n - 1))
    return {"n_units": len(units), "alpha_interval": round(1 - Do / De, 4)}


if __name__ == "__main__":
    if os.path.exists(OUT):
        raise SystemExit("srcabl_len3072_alpha.json exists; refusing to overwrite")
    res = {"srcabl_len3072_all_arms": alpha("srcabl_len3072_3judge.jsonl"),
           "srcabl_len3072_dose_1.0": alpha("srcabl_len3072_3judge.jsonl", {"dose_1.0"}),
           "srcabl_len512_all_arms": alpha("srcabl_len512_3judge.jsonl")}
    json.dump(res, open(OUT, "w"), indent=1); print(res)

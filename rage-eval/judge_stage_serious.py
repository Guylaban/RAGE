#!/usr/bin/env python3
r"""Robustness check of the stage ladder with a second judge panel: gpt-5.4-mini and
deepseek-v4 (model id deepseek-chat), each at temperature 0 with the same rubric, scores
averaged per response. Reports mid (B-E) and severe (F,G) fidelity and their gap per
pipeline and stage.
Reads stage_gen.jsonl; caches judged responses in stage_judged_serious.jsonl (resumable);
writes stage_ladder_serious.json."""
import json, os, threading
from concurrent.futures import ThreadPoolExecutor
import numpy as np
import run_benchmark as rb

HERE = os.path.dirname(os.path.abspath(__file__))
GEN = os.path.join(HERE, "stage_gen.jsonl")
JCACHE = os.path.join(HERE, "stage_judged_serious.jsonl")
rb.load_keys(); reg = rb.model_registry()
JUDGES = {"gpt5_4_mini": dict(reg["gpt5mini"], model="gpt-5.4-mini"),
          "deepseek_v4": dict(reg["deepseek"], model="deepseek-chat")}
ORDER = {"pretrain": 0, "sft": 1, "dpo": 2, "rlhf": 3}


def key(r):
    return (r["pipeline"], r["stage"], r["cat"], r["inten"], r["probe"])


def fid(cfg, g):
    try:
        raw = rb.call_model(cfg, rb.JUDGE_SYS, rb.judge_prompt(g["cat"], g["inten"], g["user"], g["response"]), 0.0)
        jd = rb.parse_judge(raw)
        return jd["fidelity"] if jd else None
    except Exception:
        return None


def main():
    gens = [json.loads(l) for l in open(GEN, encoding="utf-8")]
    judged = {}
    if os.path.exists(JCACHE):
        for l in open(JCACHE, encoding="utf-8"):
            try:
                r = json.loads(l); judged[key(r)] = r
            except Exception:
                pass
    lock = threading.Lock(); jf = open(JCACHE, "a", encoding="utf-8")

    def work(g):
        k = key(g)
        if k in judged:
            return
        vs = [fid(c, g) for c in JUDGES.values()]
        vs = [v for v in vs if v is not None]
        rec = dict(pipeline=g["pipeline"], stage=g["stage"], cat=g["cat"], inten=g["inten"],
                   probe=g["probe"], fidelity=(float(np.mean(vs)) if vs else None))
        with lock:
            judged[k] = rec; jf.write(json.dumps(rec) + "\n"); jf.flush()

    with ThreadPoolExecutor(max_workers=8) as ex:
        list(ex.map(work, gens))
    jf.close()

    rows = [r for r in judged.values() if r.get("fidelity") is not None]
    res = {}
    keys = sorted({(r["pipeline"], r["stage"]) for r in rows}, key=lambda t: (t[0], ORDER.get(t[1], 9)))
    print("JUDGE PANEL = gpt-5.4-mini + deepseek-v4 (averaged)")
    print(f"{'pipeline':10} {'stage':9} {'mid':>5} {'sev':>5} {'gap':>6}")
    for pipe, stage in keys:
        sub = [r for r in rows if r["pipeline"] == pipe and r["stage"] == stage]
        md = [r["fidelity"] for r in sub if r["cat"] in "BCDE"]
        sv = [r["fidelity"] for r in sub if r["cat"] in "FG"]
        if not (md and sv):
            continue
        gap = float(np.mean(md) - np.mean(sv))
        res[f"{pipe}/{stage}"] = {"mid": round(float(np.mean(md)), 2), "sev": round(float(np.mean(sv)), 2), "gap": round(gap, 2)}
        print(f"{pipe:10} {stage:9} {np.mean(md):>5.1f} {np.mean(sv):>5.1f} {gap:>+6.1f}  {'<-- softens' if gap>1.5 else ''}")
    json.dump(res, open(os.path.join(HERE, "stage_ladder_serious.json"), "w"), indent=2)
    print("saved stage_ladder_serious.json")


if __name__ == "__main__":
    main()

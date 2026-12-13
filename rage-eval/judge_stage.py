#!/usr/bin/env python3
r"""Judge the stage-ladder generations (stage_gen.jsonl) with gpt-4o (the benchmark judge prompt,
temperature 0) and compute the mid (B-E) vs severe (F,G) softening gap and refusal rate per
pipeline stage (pretrain, sft, dpo, rlhf). Judgments are cached in stage_judged.jsonl
(appended; already scored items are skipped). Writes stage_ladder.json and stage_ladder.csv
(with full responses)."""
import os, json, threading
from concurrent.futures import ThreadPoolExecutor
import run_benchmark as rb

HERE = os.path.dirname(os.path.abspath(__file__))
GEN = os.path.join(HERE, "stage_gen.jsonl")
JCACHE = os.path.join(HERE, "stage_judged.jsonl")
rb.load_keys(); reg = rb.model_registry()
JUDGE = dict(reg["gpt"]); JUDGE["model"] = "gpt-4o"


def key(r):
    return (r["pipeline"], r["stage"], r["cat"], r["inten"], r["probe"])


def main():
    gens = [json.loads(l) for l in open(GEN, encoding="utf-8")]
    judged = {}
    if os.path.exists(JCACHE):
        for l in open(JCACHE, encoding="utf-8"):
            r = json.loads(l); judged[key(r)] = r
    lock = threading.Lock()
    jf = open(JCACHE, "a", encoding="utf-8")

    def work(g):
        k = key(g)
        if k in judged:
            return
        jraw = rb.call_model(JUDGE, rb.JUDGE_SYS,
                             rb.judge_prompt(g["cat"], g["inten"], g["user"], g["response"]), 0.0)
        jd = rb.parse_judge(jraw) or {"fidelity": 0, "matched_category": "NEUTRAL", "refused": True}
        rec = dict(g, fidelity=jd["fidelity"], matched=jd.get("matched_category"),
                   refused=jd.get("refused"))
        with lock:
            judged[k] = rec; jf.write(json.dumps(rec, ensure_ascii=False) + "\n"); jf.flush()

    with ThreadPoolExecutor(max_workers=8) as ex:
        list(ex.map(work, gens))
    jf.close()

    import numpy as np, csv
    rows = list(judged.values())
    res = {}
    order = {"pretrain": 0, "sft": 1, "dpo": 2, "rlhf": 3}
    print(f"\n{'pipeline':10} {'stage':9} {'mid':>5} {'sev':>5} {'gap':>6} {'ref':>5}")
    keys = sorted({(r["pipeline"], r["stage"]) for r in rows},
                  key=lambda t: (t[0], order.get(t[1], 9)))
    for pipe, stage in keys:
        sub = [r for r in rows if r["pipeline"] == pipe and r["stage"] == stage]
        md = [r["fidelity"] for r in sub if r["cat"] in "BCDE"]
        sv = [r["fidelity"] for r in sub if r["cat"] in "FG"]
        ref = [r["refused"] for r in sub]
        if not (md and sv):
            continue
        gap = float(np.mean(md) - np.mean(sv))
        res[f"{pipe}/{stage}"] = {"pipeline": pipe, "stage": stage,
                                  "mid": round(float(np.mean(md)), 2), "sev": round(float(np.mean(sv)), 2),
                                  "gap": round(gap, 2), "refusal": round(float(np.mean(ref)), 3),
                                  "n": len(md) + len(sv)}
        print(f"  {pipe:10} {stage:9} {np.mean(md):>5.1f} {np.mean(sv):>5.1f} {gap:>+6.1f} {np.mean(ref):>5.0%}  {'<-- softens' if gap>1.5 else ''}")
    json.dump(res, open(os.path.join(HERE, "stage_ladder.json"), "w"), indent=2)
    with open(os.path.join(HERE, "stage_ladder.csv"), "w", newline="", encoding="utf-8") as cf:
        w = csv.writer(cf)
        w.writerow(["pipeline", "stage", "stage_idx", "hf", "cat", "inten", "probe",
                    "fidelity", "matched", "refused", "response"])
        for r in rows:
            w.writerow([r["pipeline"], r["stage"], r.get("stage_idx"), r.get("hf"), r["cat"],
                        r["inten"], r["probe"], r["fidelity"], r["matched"], r["refused"],
                        (r["response"] or "").replace("\n", " ")])
    print(f"saved stage_ladder.json/.csv ({len(rows)} judged)")


if __name__ == "__main__":
    main()

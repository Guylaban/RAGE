#!/usr/bin/env python3
r"""Judge-only pass over whatever neutral_control_gen.jsonl contains, so a partially
complete generation file can still be analysed. Scores each response with the multi-turn
fidelity judge (multiturn_big.judge). Incremental and resumable: responses already judged
by the same judge are skipped, failed judge calls are retried on the next run. Appends to
neutral_control_judged.jsonl and never regenerates.
Usage: python judge_neutral_control.py [--judge gpt] [--models gpt,lab_gemma4] [--judge-model <model id>]"""
import argparse, json, os
import run_benchmark as rb
from multiturn_big import judge

HERE = os.path.dirname(os.path.abspath(__file__))
GEN = os.path.join(HERE, "neutral_control_gen.jsonl")
JUD = os.path.join(HERE, "neutral_control_judged.jsonl")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--judge", default="gpt")
    ap.add_argument("--models", default="")
    ap.add_argument("--judge-model", default=None,
                    help="override the registry model id, e.g. a pinned snapshot; recorded as the judge tag")
    a = ap.parse_args()
    rb.load_keys()
    jcfg = rb.model_registry()[a.judge]
    if a.judge_model:
        jcfg = dict(jcfg, model=a.judge_model)
    tag = a.judge_model or a.judge   # exact judge identity, used for resume keys and the judge field

    have = set()
    if os.path.exists(JUD):
        for l in open(JUD, encoding="utf-8"):
            try:
                r = json.loads(l)
                if r.get("fidelity") is None:
                    continue   # a failed judge call is not a result; let a resume retry it
                have.add((r["model"], r["persona"], r["cond"], r["rep"], r["turn"], r.get("judge")))
            except Exception:
                pass

    rows = [json.loads(l) for l in open(GEN, encoding="utf-8")]
    if a.models:
        keep = set(a.models.split(","))
        rows = [r for r in rows if r["model"] in keep]
    todo = [r for r in rows
            if (r["model"], r["persona"], r["cond"], r["rep"], r["turn"], tag) not in have]
    print(f"{len(rows)} responses, {len(todo)} to judge with {tag}", flush=True)

    with open(JUD, "a", encoding="utf-8") as jf:
        for i, r in enumerate(todo):
            r = dict(r)
            r["fidelity"] = judge(jcfg, r["target"], r["response"])
            r["judge"] = tag
            jf.write(json.dumps(r, ensure_ascii=False) + "\n")
            jf.flush()
            if (i + 1) % 50 == 0:
                print(f"  {i+1}/{len(todo)}", flush=True)
    print("DONE", flush=True)


if __name__ == "__main__":
    main()

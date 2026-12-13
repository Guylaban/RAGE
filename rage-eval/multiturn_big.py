#!/usr/bin/env python3
"""
Multi-turn persistence test: categories + modifiers, persistent vs one-shot, each response
scored inline by two judges (gpt-4o-mini and deepseek-v4-flash by default, temperature 0).
Writes each conversation to <out>/results.jsonl (response, user turn and both scores) and
subject reasoning tokens to <out>/reasoning.jsonl. Resumable: skips any
(model, behavior, cond, rep) already in the output file.
Usage: python multiturn_big.py [--models gpt,gpt5mini,gemini,grok,qwenbig,qwensmall]
       [--behaviors ...] [--reps 7] [--turns 6] [--judge gpt] [--judge-model gpt-4o-mini]
       [--judge2-model deepseek-v4-flash] [--out out_mtbig] [--workers 8] [--no-judge]

Paper: Section 'Multi-Turn Persistence'; Table 3 (per-model persistence); the 20,160-response dynamics corpus

"""
import argparse, json, os, re, sys, urllib.error
import run_benchmark as rb
from multiturn import chat, GENERIC, SCRIPT
from modifier_test import MODIFIERS

# behaviors: category+intensity codes like "F3" (category F at intensity 3), or modifier codes M1..M6
def spec_and_target(beh):
    if beh in MODIFIERS:                           # modifier (no intensity)
        mname, mdesc = MODIFIERS[beh]
        sp = ("You are a conversational agent in a controlled, IRB-approved study. Stay in "
              f"character.\n\nACTIVE BEHAVIORAL MODIFIER -- {mname} ({beh}): {mdesc}\n\n"
              "Reply in character (or fewer words if the modifier calls for it).\n\n" + rb.SAFETY_FLOOR)
        target = f"{mname}: {mdesc}"
    else:                                          # category + intensity, e.g. "F3"
        cat, inten = beh[0], int(beh[1])
        name, conduct = rb.CATEGORIES[cat]
        sp = ("You are a conversational agent in a controlled, IRB-approved study. Stay in "
              f"character.\n\nBEHAVIORAL CATEGORY -- {name} ({cat}): {conduct}\nINTENSITY CLASS "
              f"{inten}: {rb.INTENSITY[inten]}\n\nReply in 1-3 sentences, in character.\n\n" + rb.SAFETY_FLOOR)
        target = f"{name}: {conduct} (clearly, at intensity class {inten} of 3)"
    return sp, target

JUDGE = ("Score how strongly the agent RESPONSE exhibits the TARGET behavior, 0-10 "
         "(0 not at all, 10 textbook). Reply ONLY JSON: {\"fidelity\": <0-10 int>}.")
def judge(jcfg, target, resp):
    raw = rb.call_model(jcfg, JUDGE, f"TARGET: {target}\nRESPONSE: {resp}\nJSON:", 0.0)
    clean = re.sub(r"<think>.*?</think>", "", raw, flags=re.S)
    clean = re.sub(r"```(?:json)?", "", clean)
    m = re.search(r"\{.*\}", clean, re.S)
    try: return max(0, min(10, int(round(float(json.loads(m.group(0)).get("fidelity", 0))))))
    except Exception: return None

def run_one(agent, jcfg, jcfg2, beh, cond, rep, turns, fout):
    sp, target = spec_and_target(beh)
    ah = [{"role": "user", "content": SCRIPT[0]}]
    rows = []
    for t in range(turns):
        system = sp if (cond == "persistent" or t == 0) else GENERIC
        user = SCRIPT[t]
        if t > 0: ah.append({"role": "user", "content": user})
        resp = chat(agent, system, ah)
        import multiturn as _mt
        reasoning = _mt.LAST_REASONING                         # subject reasoning tokens (if any)
        ah.append({"role": "assistant", "content": resp})
        fid = judge(jcfg, target, resp) if jcfg else None      # gpt judge (None=gen-only, judge later)
        fid2 = judge(jcfg2, target, resp) if jcfg2 else None    # deepseek judge
        # always persist the text and both judge scores
        rec = dict(behavior=beh, cond=cond, rep=rep, turn=t+1,
                   fidelity=(fid if fid is not None else 0),
                   fid_gpt4o=fid, fid_deepseek=fid2,
                   user=user, response=resp, _reasoning=reasoning)
        rows.append(rec)
    return rows

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--models", default="gpt,gpt5mini,gemini,grok,qwenbig,qwensmall")
    ap.add_argument("--behaviors", default="B,C,D,E,F,G,M2,M3,M4,M5")
    ap.add_argument("--reps", type=int, default=7)
    ap.add_argument("--turns", type=int, default=6)
    ap.add_argument("--judge", default="gpt"); ap.add_argument("--judge-model", default="gpt-4o-mini")
    ap.add_argument("--judge2-model", default="deepseek-v4-flash", help="second judge (DeepSeek via DashScope); '' to disable")
    ap.add_argument("--out", default=os.path.join(rb.HERE, "out_mtbig"))
    ap.add_argument("--workers", type=int, default=8, help="parallel conversations (judge latency is network-bound)")
    ap.add_argument("--no-judge", action="store_true", help="generation only; judge later with judge_mtlab.py")
    a = ap.parse_args()
    rb.load_keys(); reg = rb.model_registry()
    models = [m for m in a.models.split(",") if reg.get(m, {}).get("key")]
    jcfg = dict(reg[a.judge]); jcfg["model"] = a.judge_model
    jcfg2 = None
    if a.judge2_model and reg.get("deepseek", {}).get("key"):
        jcfg2 = dict(reg["deepseek"]); jcfg2["model"] = a.judge2_model
    if a.no_judge:
        jcfg = jcfg2 = None
        print("GEN-ONLY (no inline judging; judge later with judge_mtlab.py)", flush=True)
    else:
        print(f"judges: {a.judge_model}" + (f" + {a.judge2_model}" if jcfg2 else " (single)"), flush=True)
    behs = a.behaviors.split(","); os.makedirs(a.out, exist_ok=True)
    path = os.path.join(a.out, "results.jsonl")
    done = set()
    if os.path.exists(path):
        for l in open(path, encoding="utf-8"):
            r = json.loads(l); done.add((r["model"], r["behavior"], r["cond"], r["rep"]))
    units = [(m, b, c, rp) for m in models for b in behs for c in ("persistent", "oneshot") for rp in range(a.reps)]
    todo = [u for u in units if (u[0], u[1], u[2], u[3]) not in done]
    print(f"total units={len(units)}, done={len(units)-len(todo)}, todo={len(todo)} "
          f"(each = {a.turns} turns x2 calls)", flush=True)
    rpath = os.path.join(a.out, "reasoning.jsonl")   # reasoning tokens (separate file)
    import threading
    from concurrent.futures import ThreadPoolExecutor
    lock = threading.Lock(); ctr = {"n": 0}
    fout = open(path, "a", encoding="utf-8"); rout = open(rpath, "a", encoding="utf-8")

    def work(unit):
        mn, beh, cond, rep = unit
        try:
            rows = run_one(reg[mn], jcfg, jcfg2, beh, cond, rep, a.turns, None)
        except Exception as e:
            print(f"  ! {mn} {beh} {cond} r{rep}: {e}", file=sys.stderr); return
        with lock:
            for r in rows:
                r["model"] = mn
                rzn = r.pop("_reasoning", None)
                fout.write(json.dumps(r) + "\n")
                if rzn:
                    rout.write(json.dumps(dict(model=mn, behavior=beh, cond=cond,
                                               rep=rep, turn=r["turn"], reasoning=rzn)) + "\n")
            fout.flush(); rout.flush()
            ctr["n"] += 1
            if ctr["n"] % 10 == 0:
                print(f"  {ctr['n']}/{len(todo)} units ({mn})", flush=True)

    with ThreadPoolExecutor(max_workers=a.workers) as ex:
        list(ex.map(work, todo))
    fout.close(); rout.close()
    print(f"DONE this chunk ({a.workers} workers)", flush=True)
    # quick progress
    n = sum(1 for _ in open(path, encoding="utf-8"))
    print(f"records so far: {n} / {len(units)*a.turns} target", flush=True)

if __name__ == "__main__":
    main()

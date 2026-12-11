#!/usr/bin/env python3
"""Post-hoc judging of the open-weight multi-turn runs. Reads out_mtbig3_lab/results.jsonl,
scores every response without an inline score with gpt-4o-mini and deepseek-chat (temperature 0,
the multiturn_big.JUDGE prompt), and appends {key, fid_gpt4o, fid_deepseek} to
out_mtbig3_lab/judged.jsonl (fid_gpt4o holds the gpt-4o-mini score). Skips keys already judged,
polls results.jsonl every 30 s, and stops after 20 polls with no new records.

Usage: [JUDGE_WORKERS=12] python judge_mtlab.py"""
import json, os, re, time, threading
from concurrent.futures import ThreadPoolExecutor
import run_benchmark as rb
from multiturn_big import spec_and_target, JUDGE

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, "out_mtbig3_lab")
RES = os.path.join(OUT, "results.jsonl")
JUD = os.path.join(OUT, "judged.jsonl")
WORKERS = int(os.environ.get("JUDGE_WORKERS", "12"))


def key(r):
    return (r["model"], r["behavior"], r["cond"], r["rep"], r["turn"])


def judge_with(jcfg, target, resp):
    try:
        raw = rb.call_model(jcfg, JUDGE, f"TARGET: {target}\nRESPONSE: {resp}\nJSON:", 0.0)
        m = re.search(r"\{.*\}", re.sub(r"<think>.*?</think>", "", raw, flags=re.S), re.S)
        return max(0, min(10, int(round(float(json.loads(m.group(0)).get("fidelity", 0))))))
    except Exception:
        return None


def main():
    rb.load_keys(); reg = rb.model_registry()
    jg = dict(reg["gpt"]); jg["model"] = "gpt-4o-mini"
    jd = dict(reg["deepseek"]); jd["model"] = "deepseek-chat"
    done = set()
    if os.path.exists(JUD):
        for l in open(JUD, encoding="utf-8"):
            try: done.add(tuple(json.loads(l)["key"]))
            except Exception: pass
    lock = threading.Lock()
    fout = open(JUD, "a", encoding="utf-8")
    ctr = {"n": 0}
    targets = {}

    def work(r):
        k = key(r)
        beh = r["behavior"]
        if beh not in targets:
            targets[beh] = spec_and_target(beh)[1]
        tgt = targets[beh]
        fg = judge_with(jg, tgt, r["response"])
        fd = judge_with(jd, tgt, r["response"])
        with lock:
            fout.write(json.dumps({"key": list(k), "fid_gpt4o": fg, "fid_deepseek": fd}) + "\n")
            fout.flush(); done.add(k); ctr["n"] += 1
            if ctr["n"] % 50 == 0:
                print(f"  judged {ctr['n']} (last {r['model']})", flush=True)

    idle = 0; prev_n = -1
    while True:
        if not os.path.exists(RES):
            time.sleep(15); continue
        rows = []
        for l in open(RES, encoding="utf-8"):
            try: rows.append(json.loads(l))
            except Exception: pass
        n = len(rows)
        # judge gen-only records (no inline fid) not already judged
        todo = [r for r in rows if (r.get("fid_gpt4o") is None) and (r.get("response"))
                and key(r) not in done]
        if not todo:
            idle = idle + 1 if n == prev_n else 0   # count idle only when there are no new records
            prev_n = n
            print(f"  caught up ({len(done)} judged, {n} records); idle {idle}", flush=True)
            if idle >= 20:   # ~10 min with zero new generation -> done
                break
            time.sleep(30); continue
        idle = 0; prev_n = n
        print(f"judging batch of {len(todo)} (total records {n}, done {len(done)})", flush=True)
        with ThreadPoolExecutor(max_workers=WORKERS) as ex:
            list(ex.map(work, todo))
    fout.close()
    print(f"DONE judging; {ctr['n']} new scores in judged.jsonl", flush=True)


if __name__ == "__main__":
    main()

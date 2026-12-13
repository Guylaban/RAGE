#!/usr/bin/env python3
r"""Second judge on the neutral-persona control, with a 2,000-token budget.

judge_neutral_control.py calls the judge through run_benchmark.call_model, which caps
the completion at 256 tokens. deepseek-v4-flash is a reasoning model, and on longer
responses its reasoning can use up that budget before the JSON score is printed. This
script scores every record of neutral_control_gen.jsonl that has no score from
deepseek-v4-flash-0731 yet, with the identical judge prompt (multiturn_big.JUDGE),
temperature 0 and a 2,000-token budget, so the score can be emitted.

Appends to neutral_control_judged.jsonl (same judge tag, plus judge_max_tokens=2000) and
writes any judge reasoning to the separate sidecar neutral_control_judge_reasoning.jsonl,
keyed to the record. Nothing is overwritten.

Paper: Technical Appendix, neutral-persona control (app:neutral)

"""
import json, os, re, threading, time
from concurrent.futures import ThreadPoolExecutor
import run_benchmark as rb
from multiturn_big import JUDGE

HERE = os.path.dirname(os.path.abspath(__file__))
GEN = os.path.join(HERE, "neutral_control_gen.jsonl")
JUD = os.path.join(HERE, "neutral_control_judged.jsonl")
RSN = os.path.join(HERE, "neutral_control_judge_reasoning.jsonl")
TAG = "deepseek-v4-flash-0731"
LOCK = threading.Lock()
key = lambda r: (r["model"], r["persona"], r["cond"], r["rep"], r["turn"])


def call(cfg, user):
    payload = {"model": TAG, "temperature": 0.0, "max_tokens": 2000,
               "messages": [{"role": "system", "content": JUDGE}, {"role": "user", "content": user}]}
    headers = {"Authorization": f"Bearer {cfg['key']}", "Content-Type": "application/json"}
    last = None
    for attempt in range(4):
        try:
            msg = rb._post(cfg["base"].rstrip("/") + "/chat/completions", headers, payload, timeout=180)["choices"][0]["message"]
            return (msg.get("content") or "").strip(), (msg.get("reasoning_content") or msg.get("reasoning"))
        except Exception as e:
            last = e; time.sleep(3 * (attempt + 1))
    return None, "CALL FAILED: " + str(last)[:200]


def parse(raw):
    if not raw:
        return None
    clean = re.sub(r"```(?:json)?", "", re.sub(r"<think>.*?</think>", "", raw, flags=re.S))
    m = re.search(r"\{.*\}", clean, re.S)
    try:
        return max(0, min(10, int(round(float(json.loads(m.group(0)).get("fidelity", 0))))))
    except Exception:
        return None


def main():
    rb.load_keys()
    cfg = rb.model_registry()["deepseek_dashscope"]
    scored = set()
    for l in open(JUD, encoding="utf-8"):
        try:
            r = json.loads(l)
        except Exception:
            continue
        if r.get("judge") == TAG and r.get("fidelity") is not None:
            scored.add(key(r))
    gen = [json.loads(l) for l in open(GEN, encoding="utf-8")]
    todo = [r for r in gen if key(r) not in scored]
    print(f"{len(gen)} responses, {len(scored)} scored by {TAG}, to score {len(todo)}", flush=True)

    def work(r):
        raw, rsn = call(cfg, f"TARGET: {r['target']}\nRESPONSE: {r['response']}\nJSON:")
        out = dict(r); out["fidelity"] = parse(raw); out["judge"] = TAG; out["judge_max_tokens"] = 2000
        with LOCK:
            with open(JUD, "a", encoding="utf-8") as f:
                f.write(json.dumps(out, ensure_ascii=False) + "\n")
            with open(RSN, "a", encoding="utf-8") as f:
                f.write(json.dumps({"key": list(key(r)), "judge": TAG, "raw": raw, "reasoning": rsn},
                                   ensure_ascii=False) + "\n")
        return out["fidelity"]

    with ThreadPoolExecutor(max_workers=8) as ex:
        res = list(ex.map(work, todo))
    print(f"retried {len(res)}: scored {sum(x is not None for x in res)}, still unscored {sum(x is None for x in res)}", flush=True)


if __name__ == "__main__":
    main()

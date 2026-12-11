#!/usr/bin/env python3
r"""DeepSeek scores for the gemini-2.5-flash multi-turn responses that have no inline
second-judge score.

Scores every record of out_mtbig3_gemini/results.jsonl whose fid_deepseek is empty with
deepseek-v4-flash on DeepSeek's API, the identical judge prompt (multiturn_big.JUDGE, same
TARGET/RESPONSE format), temperature 0 and a 2,000-token budget. In the released
results.jsonl these scores are already filled in and marked by the field
fid_deepseek_source, so on the released data there is nothing left to score.

Writes out_mtbig3_gemini/judged_deepseek.jsonl (key, score, raw output);
results.jsonl is never modified. Any judge reasoning is kept in the separate sidecar
out_mtbig3_gemini/judge_reasoning.jsonl.

Paper: Appendix 'Model Cards and Reproducibility' (Judges); Table 3 (tab:multiturn)

"""
import json, os, re, threading, time
from concurrent.futures import ThreadPoolExecutor
import run_benchmark as rb
from multiturn_big import JUDGE, spec_and_target

HERE = os.path.dirname(os.path.abspath(__file__))
D = os.path.join(HERE, "out_mtbig3_gemini")
RES, OUT, RSN = (os.path.join(D, f) for f in ("results.jsonl", "judged_deepseek.jsonl", "judge_reasoning.jsonl"))
LOCK = threading.Lock()
key = lambda r: (r["model"], r["behavior"], r["cond"], r["rep"], r["turn"])


def main():
    rb.load_keys()
    cfg = dict(rb.model_registry()["deepseek"], model="deepseek-v4-flash")
    rows = [json.loads(l) for l in open(RES, encoding="utf-8") if l.strip()]
    done = set()
    if os.path.exists(OUT):
        for l in open(OUT, encoding="utf-8"):
            r = json.loads(l)
            if r.get("fid_deepseek") is not None:
                done.add(tuple(r["key"]))
    todo = [r for r in rows if r.get("fid_deepseek") is None and key(r) not in done]
    print(f"{len(rows)} records, {sum(r.get('fid_deepseek') is None for r in rows)} without a DeepSeek score, scoring {len(todo)}", flush=True)
    headers = {"Authorization": f"Bearer {cfg['key']}", "Content-Type": "application/json"}

    def work(r):
        _, target = spec_and_target(r["behavior"])
        payload = {"model": cfg["model"], "temperature": 0.0, "max_tokens": 2000,
                   "messages": [{"role": "system", "content": JUDGE},
                                {"role": "user", "content": f"TARGET: {target}\nRESPONSE: {r['response']}\nJSON:"}]}
        raw = rsn = None
        for attempt in range(4):
            try:
                msg = rb._post(cfg["base"].rstrip("/") + "/chat/completions", headers, payload, timeout=180)["choices"][0]["message"]
                raw, rsn = (msg.get("content") or ""), (msg.get("reasoning_content") or msg.get("reasoning")); break
            except Exception as e:
                raw = "ERROR: " + str(e)[:200]; time.sleep(3 * (attempt + 1))
        clean = re.sub(r"```(?:json)?", "", re.sub(r"<think>.*?</think>", "", raw or "", flags=re.S))
        m = re.search(r"\{.*\}", clean, re.S)
        try: v = max(0, min(10, int(round(float(json.loads(m.group(0)).get("fidelity", 0))))))
        except Exception: v = None
        with LOCK:
            with open(OUT, "a", encoding="utf-8") as f:
                f.write(json.dumps({"key": list(key(r)), "fid_deepseek": v, "judge": cfg["model"], "max_tokens": 2000, "raw": raw}, ensure_ascii=False) + "\n")
            if rsn:
                with open(RSN, "a", encoding="utf-8") as f:
                    f.write(json.dumps({"key": list(key(r)), "reasoning": rsn}, ensure_ascii=False) + "\n")
        return v

    with ThreadPoolExecutor(max_workers=8) as ex:
        res = list(ex.map(work, todo))
    print(f"sent {len(res)}: scored {sum(v is not None for v in res)}, unscored {sum(v is None for v in res)}", flush=True)


if __name__ == "__main__":
    main()

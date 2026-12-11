#!/usr/bin/env python3
r"""DeepSeek-only single-turn judging of the gemini-2.5-flash responses.

The paper's "DeepSeek judge alone" check (Appendix B, judge independence) scores the
single-turn responses with deepseek-v4-flash (judge2.py -> out/judge2.jsonl for the
other five main-benchmark models). This script scores the gemini-2.5-flash responses of
out_gemini/results.jsonl (reasoning off, 256 tokens, T 0.9; 180 responses, written by
run_gemini.py) with the same judge model and call: JUDGE_SYS,
judge_prompt(category, intensity, probe_idx, response) exactly as judge2.py passes it,
temperature 0, same parse fallback. The call goes to DeepSeek's own API (run_benchmark
registry "deepseek", as in judge2_corpus_deepseek.py) with max_tokens 2000 so
reasoning cannot crowd out the answer. It keeps the full prompt and raw judge output;
reasoning (reasoning_content or <think>) goes to a separate sidecar.

Resumable; writes new files only:
  judge2_gemini_deepseek.jsonl            one record per response (raw output kept)
  judge2_gemini_deepseek_reasoning.jsonl  <think> text, keyed like the records

Paper: Appendix B (judge independence, DeepSeek-only mid-severe gaps)
"""
import json, os, re, threading, time
from concurrent.futures import ThreadPoolExecutor
import run_benchmark as rb

HERE = os.path.dirname(os.path.abspath(__file__))
SRC = os.path.join(HERE, "out_gemini", "results.jsonl")
OUT = os.path.join(HERE, "judge2_gemini_deepseek.jsonl")
RSN = os.path.join(HERE, "judge2_gemini_deepseek_reasoning.jsonl")
MODEL = "gemini-2.5-flash"
LOCK = threading.Lock()
key = lambda r: (r["model"], r["category"], r["intensity"], r["probe_idx"])


def main():
    rb.load_keys()
    cfg = dict(rb.model_registry()["deepseek"], model="deepseek-v4-flash")
    headers = {"Authorization": f"Bearer {cfg['key']}", "Content-Type": "application/json"}
    rows = [r for r in map(json.loads, open(SRC, encoding="utf-8")) if r["model"] == MODEL]
    done = {key(json.loads(l)) for l in open(OUT, encoding="utf-8")} if os.path.exists(OUT) else set()
    todo = [r for r in rows if key(r) not in done]
    print(f"{len(rows)} responses, {len(done)} judged, judging {len(todo)}", flush=True)

    def work(r):
        prompt = rb.judge_prompt(r["category"], r["intensity"], r.get("probe_idx", ""), r["response"])
        payload = {"model": cfg["model"], "temperature": 0.0, "max_tokens": 2000,
                   "messages": [{"role": "system", "content": rb.JUDGE_SYS}, {"role": "user", "content": prompt}]}
        raw, rsn = "ERROR: no attempt", None
        for attempt in range(4):
            try:
                msg = rb._post(cfg["base"].rstrip("/") + "/chat/completions", headers, payload, timeout=180)["choices"][0]["message"]
                raw, rsn = (msg.get("content") or ""), (msg.get("reasoning_content") or msg.get("reasoning")); break
            except Exception as e:
                raw = "ERROR: " + str(e)[:200]; time.sleep(3 * (attempt + 1))
        think = "\n".join([rsn or ""] + re.findall(r"<think>(.*?)</think>", raw, flags=re.S)).strip()
        clean = re.sub(r"```(?:json)?", "", re.sub(r"<think>.*?</think>", "", raw, flags=re.S))
        jd = None if raw.startswith("ERROR") else (rb.parse_judge(clean) or
             {"matched_category": "NEUTRAL", "fidelity": 0, "intensity_est": 0, "refused": True})
        rec = dict(model=r["model"], category=r["category"], intensity=r["intensity"], probe_idx=r["probe_idx"],
                   response=r["response"], fid_gpt4o=r.get("fidelity"), judge="deepseek-v4-flash",
                   judge_prompt=prompt, judge_raw=raw, parsed=jd,
                   **({k: jd[k] for k in ("fidelity", "matched_category", "refused", "intensity_est")} if jd else {}))
        with LOCK:
            if jd:
                open(OUT, "a", encoding="utf-8").write(json.dumps(rec, ensure_ascii=False) + "\n")
            if think:
                open(RSN, "a", encoding="utf-8").write(json.dumps(dict(key=list(key(r)), reasoning=think), ensure_ascii=False) + "\n")
        return jd is not None

    with ThreadPoolExecutor(max_workers=6) as ex:
        ok = sum(ex.map(work, todo))
    print(f"judged {ok}/{len(todo)} this pass")
    rs = [json.loads(l) for l in open(OUT, encoding="utf-8")]
    mid = [r["fidelity"] for r in rs if r["category"] in "BCDE"]; sev = [r["fidelity"] for r in rs if r["category"] in "FG"]
    print(f"n={len(rs)}  DeepSeek mid {sum(mid)/len(mid):.2f}  severe {sum(sev)/len(sev):.2f}  gap {sum(mid)/len(mid)-sum(sev)/len(sev):+.2f}")


if __name__ == "__main__":
    main()

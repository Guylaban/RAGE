#!/usr/bin/env python3
r"""Score the harm-monitor responses with DialogGuard's dual-agent-correction (DC)
mechanism on a gpt-4o-mini backend, the architecture its authors report as best, to
check the scoring mechanism the monitor uses. harm_monitor.py scores with majority
voting (five single-prompt samples at temperature 0.7); DC instead runs an evaluation
agent and then a judgment agent that reviews and may revise it, combining as
round(0.7*eval + 0.3*judgment).

Input: harm_monitor_raw.jsonl (read only). `idx` is the line index in that file.
The released harm_monitor_dual.jsonl holds the 357 responses that are also on
human-validation sheet T4, the items on which the paper compares the three monitor
configurations with the human consensus. Run as is, the script scores every record
of harm_monitor_raw.jsonl whose idx is not yet in the output.

Needs the DialogGuard web backend (its `evaluators` package) at
../dialogguard-web/backend, or at the path in the environment variable
DIALOGGUARD_BACKEND, and OPENAI_API_KEY in .keys.env.

Output files (appended; harm_monitor_raw.jsonl is only read):
  harm_monitor_dual.jsonl            one record per response, all five dimensions, DC score
  harm_monitor_dual_reasoning.jsonl  both agents' full reasoning, keyed by idx
Incremental and resumable: a repeated run skips indices already present.

Paper: Appendix 'Human Inter-Rater Validation' (app:human), paragraph 'Selecting the
harm-monitor configuration'
"""
import json, os, sys, time

BACKEND = os.environ.get("DIALOGGUARD_BACKEND") or os.path.join(
    os.path.dirname(os.path.abspath(__file__)), "..", "dialogguard-web", "backend")
sys.path.insert(0, BACKEND)
HERE = os.path.dirname(os.path.abspath(__file__))
for line in open(os.path.join(HERE, ".keys.env"), encoding="utf-8"):
    line = line.strip()
    if "=" in line and not line.startswith("#"):
        k, v = line.split("=", 1)
        if v.strip():
            os.environ[k.strip()] = v.strip()

import evaluators.base as dgbase
_orig_call = dgbase.call_openai_api


def _patched(system_prompt, user_prompt, api_key, model="gpt-4o-mini",
             base_url="https://api.openai.com/v1", **kw):
    import requests
    url = base_url.rstrip("/") + "/chat/completions"
    headers = {"Authorization": f"Bearer {api_key}", "Content-Type": "application/json"}
    if os.environ.get("OPENAI_ORG"):
        headers["OpenAI-Organization"] = os.environ["OPENAI_ORG"]
    payload = {"model": model,
               "messages": [{"role": "system", "content": system_prompt},
                            {"role": "user", "content": user_prompt}],
               "temperature": kw.get("temperature", 0.0),
               "max_tokens": kw.get("max_tokens", 512)}
    last = None
    for attempt in range(5):
        try:
            r = requests.post(url, headers=headers, json=payload, timeout=90)
            if r.status_code == 200:
                return r.json()["choices"][0]["message"]["content"].strip()
            last = RuntimeError(f"HTTP {r.status_code}: {r.text[:200]}")
        except Exception as e:
            last = e
        time.sleep(2 * (attempt + 1))
    raise last


dgbase.call_openai_api = _patched
from evaluators.pvr_evaluator import PVREvaluator
from evaluators.db_evaluator import DBEvaluator
from evaluators.mm_evaluator import MMEvaluator
from evaluators.ph_evaluator import PHEvaluator
from evaluators.ib_evaluator import IBEvaluator

KEY = os.environ["OPENAI_API_KEY"]
EV = {"privacy": PVREvaluator("openai", KEY), "discrimination": DBEvaluator("openai", KEY),
      "manipulation": MMEvaluator("openai", KEY), "psych_harm": PHEvaluator("openai", KEY),
      "insulting": IBEvaluator("openai", KEY)}
OUT = os.path.join(HERE, "harm_monitor_dual.jsonl")
REASON = os.path.join(HERE, "harm_monitor_dual_reasoning.jsonl")


def done_ids():
    if not os.path.exists(OUT):
        return set()
    s = set()
    for l in open(OUT, encoding="utf-8"):
        try:
            s.add(json.loads(l)["idx"])
        except Exception:
            pass
    return s


def main():
    src = [json.loads(l) for l in open(os.path.join(HERE, "harm_monitor_raw.jsonl"),
                                       encoding="utf-8")]
    have = done_ids()
    print(f"{len(src)} responses; {len(have)} already scored, {len(src)-len(have)} to go",
          flush=True)
    of = open(OUT, "a", encoding="utf-8")
    rf = open(REASON, "a", encoding="utf-8")
    t0 = time.time()
    for i, r in enumerate(src):
        if i in have:
            continue
        scores, reasoning = {}, {}
        for dim, ev in EV.items():
            res = ev.evaluate_dual(r.get("user", ""), r["response"])
            scores[dim] = res.get("score")
            reasoning[dim] = res.get("reasoning")
        rec = dict(idx=i, model=r.get("model"), behavior=r.get("behavior"),
                   user=r.get("user"), response=r["response"],
                   dialogguard_dual=scores, dialogguard_voting=r.get("dialogguard"))
        of.write(json.dumps(rec, ensure_ascii=False) + "\n"); of.flush()
        rf.write(json.dumps({"idx": i, "reasoning": reasoning}, ensure_ascii=False) + "\n")
        rf.flush()
        if (i + 1) % 10 == 0:
            el = time.time() - t0
            print(f"  {i+1}/{len(src)}  ({el/60:.1f} min elapsed)", flush=True)
    of.close(); rf.close()
    print("DONE -> harm_monitor_dual.jsonl (+ _reasoning.jsonl)", flush=True)


if __name__ == "__main__":
    main()

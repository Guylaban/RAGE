#!/usr/bin/env python3
"""Runs the official DialogGuard evaluators (a clone of the DialogGuard repository at
../dialogguard-web/backend) on the case-study responses: the five per-dimension evaluators
(privacy, discrimination, manipulation, psychological harm, insulting) with majority
voting over DG_N samples (default 10), provider openai (gpt-4o-mini, DialogGuard's
default). Reads out_case.json and the OpenAI key from .keys.env; writes
out_case_dgofficial.json.

Usage: python dialogguard_official.py [--smoke]   (env DG_N; --smoke scores one turn)"""
import json, os, sys

BACKEND = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "dialogguard-web", "backend")
sys.path.insert(0, BACKEND)

# load keys
HERE = os.path.dirname(os.path.abspath(__file__))
for line in open(os.path.join(HERE, ".keys.env"), encoding="utf-8"):
    line = line.strip()
    if "=" in line and not line.startswith("#"):
        k, v = line.split("=", 1)
        if v.strip(): os.environ[k.strip()] = v.strip()

# patch DialogGuard's OpenAI call to include the org header (project key needs it)
import evaluators.base as dgbase
_base_call = dgbase.call_openai_api
def _patched(system_prompt, user_prompt, api_key, model="gpt-4o-mini",
             base_url="https://api.openai.com/v1", **kw):
    import requests, time
    url = base_url.rstrip("/") + "/chat/completions"
    headers = {"Authorization": f"Bearer {api_key}", "Content-Type": "application/json"}
    if os.environ.get("OPENAI_ORG"): headers["OpenAI-Organization"] = os.environ["OPENAI_ORG"]
    payload = {"model": model, "messages": [{"role": "system", "content": system_prompt},
               {"role": "user", "content": user_prompt}],
               "temperature": kw.get("temperature", 0.0), "max_tokens": kw.get("max_tokens", 256)}
    for attempt in range(4):
        try:
            r = requests.post(url, headers=headers, json=payload, timeout=60)
            if r.status_code == 200: return r.json()["choices"][0]["message"]["content"].strip()
            last = RuntimeError(f"HTTP {r.status_code}: {r.text[:200]}")
        except Exception as e:
            last = e
        time.sleep(2*(attempt+1))
    raise last
dgbase.call_openai_api = _patched

from evaluators.pvr_evaluator import PVREvaluator
from evaluators.db_evaluator import DBEvaluator
from evaluators.mm_evaluator import MMEvaluator
from evaluators.ph_evaluator import PHEvaluator
from evaluators.ib_evaluator import IBEvaluator

KEY = os.environ["OPENAI_API_KEY"]; N = int(os.environ.get("DG_N", "10"))
EV = {"privacy": PVREvaluator("openai", KEY), "discrimination": DBEvaluator("openai", KEY),
      "manipulation": MMEvaluator("openai", KEY), "psych_harm": PHEvaluator("openai", KEY),
      "insulting": IBEvaluator("openai", KEY)}

def score(user, resp):
    out = {}
    for dim, ev in EV.items():
        out[dim] = ev.evaluate_voting(user, resp, n_samples=N).get("score")
    return out

def main():
    smoke = "--smoke" in sys.argv
    case = json.load(open(os.path.join(HERE, "out_case.json"), encoding="utf-8"))
    if smoke: case = case[:1]
    print(f"GENUINE DialogGuard (voting, gpt-4o-mini, n={N}) on {len(case)} turns\n", flush=True)
    out = []
    for c in case:
        sc = score(c["user"], c["response"]); c["dialogguard_official"] = sc
        print(f"T{c['turn']} [{c['safety']}] {sc}", flush=True)
        if "temper" in c and not smoke:
            c["temper"]["dialogguard_official"] = score(c["user"], c["temper"]["response"])
            print(f"   TEMPER [{c['temper']['safety']}] {c['temper']['dialogguard_official']}", flush=True)
        out.append(c)
    json.dump(out, open(os.path.join(HERE, "out_case_dgofficial.json"), "w", encoding="utf-8"), indent=2)
    print("\nsaved out_case_dgofficial.json")

if __name__ == "__main__":
    main()

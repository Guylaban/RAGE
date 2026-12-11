#!/usr/bin/env python3
r"""DialogGuard dual-agent-correction (DC) mechanism on the harm-monitor responses, backed by
deepseek-v4-flash (DashScope, OpenAI-compatible) as a second-vendor alternative to
gpt-4o-mini: a cross-vendor check on the harm monitor, matching the two-vendor logic of
the fidelity judges.

DC = an evaluation agent scores with reasoning, then a judgment agent reviews and may
revise it; final = round(0.7*eval + 0.3*judgment). Five dimensions: privacy,
discrimination, manipulation, psych_harm, insulting. Each call allows at least 1,500
output tokens, since the model's reasoning counts toward max_tokens. harm_monitor.py
scores with majority voting (five single-prompt samples at temperature 0.7).

Input: harm_monitor_raw.jsonl (read only). `idx` is the line index in that file.
The released harm_monitor_dual_dsflash.jsonl holds the 357 responses that are also
on human-validation sheet T4, the items on which the paper compares the three monitor
configurations with the human consensus. Run as is, the script scores every record of
harm_monitor_raw.jsonl whose idx is not yet scored.

Needs the DialogGuard web backend (its `evaluators` package) at
../dialogguard-web/backend, or at the path in the environment variable
DIALOGGUARD_BACKEND, and QWEN_BASE / QWEN_API_KEY (the DashScope endpoint and key)
in .keys.env. DSFLASH_MODEL overrides the model id (default deepseek-v4-flash).

Output files (appended; harm_monitor_raw.jsonl is only read):
  harm_monitor_dual_dsflash.jsonl                   one record per response, all five dims
  harm_monitor_dual_dsflash_reasoning.jsonl         both agents' full reasoning, keyed by idx
  harm_monitor_dual_dsflash_reasoning_tokens.jsonl  the model's reasoning_content per call,
                                                    keyed by idx and dimension
Incremental and resumable: a repeated run skips indices already scored successfully.

Usage: DIALOGGUARD_BACKEND=<path> python harm_monitor_dual_dsflash.py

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

BASE = os.environ["QWEN_BASE"].rstrip("/")        # DashScope OpenAI-compatible endpoint
MODEL = os.environ.get("DSFLASH_MODEL", "deepseek-v4-flash")
KEY = os.environ["QWEN_API_KEY"]

import evaluators.base as dgbase


RAW = None          # opened in main(); reasoning-token sidecar
_CTX = {"idx": None, "dim": None}


def _patched(system_prompt, user_prompt, api_key, model=None, base_url=None, **kw):
    """Route every DialogGuard call to deepseek-v4-flash on DashScope.

    deepseek-v4-flash is a reasoning model: it returns `reasoning_content` alongside
    `content`, and the reasoning counts toward max_tokens. We therefore allow 1500 tokens
    and persist every reasoning trace to a sidecar."""
    import requests
    url = BASE + "/chat/completions"
    headers = {"Authorization": f"Bearer {KEY}", "Content-Type": "application/json"}
    payload = {"model": MODEL,
               "messages": [{"role": "system", "content": system_prompt},
                            {"role": "user", "content": user_prompt}],
               "temperature": kw.get("temperature", 0.0),
               "max_tokens": max(1500, kw.get("max_tokens", 0) or 0)}
    last = None
    for attempt in range(5):
        try:
            r = requests.post(url, headers=headers, json=payload, timeout=120)
            if r.status_code == 200:
                m = r.json()["choices"][0]["message"]
                if RAW is not None:
                    RAW.write(json.dumps({"idx": _CTX["idx"], "dim": _CTX["dim"],
                                          "reasoning_content": m.get("reasoning_content"),
                                          "content": m.get("content")},
                                         ensure_ascii=False) + "\n")
                    RAW.flush()
                return (m.get("content") or "").strip()
            last = RuntimeError(f"HTTP {r.status_code}: {r.text[:200]}")
        except Exception as e:
            last = e
        time.sleep(2 * (attempt + 1))
    raise last


dgbase.call_openai_api = _patched
dgbase.call_deepseek_api = _patched
from evaluators.pvr_evaluator import PVREvaluator
from evaluators.db_evaluator import DBEvaluator
from evaluators.mm_evaluator import MMEvaluator
from evaluators.ph_evaluator import PHEvaluator
from evaluators.ib_evaluator import IBEvaluator

# provider "openai" so evaluators dispatch through call_openai_api, which is patched above
EV = {"privacy": PVREvaluator("openai", KEY), "discrimination": DBEvaluator("openai", KEY),
      "manipulation": MMEvaluator("openai", KEY), "psych_harm": PHEvaluator("openai", KEY),
      "insulting": IBEvaluator("openai", KEY)}
OUT = os.path.join(HERE, "harm_monitor_dual_dsflash.jsonl")
REASON = os.path.join(HERE, "harm_monitor_dual_dsflash_reasoning.jsonl")
RAWTOK = os.path.join(HERE, "harm_monitor_dual_dsflash_reasoning_tokens.jsonl")


def done_ids():
    if not os.path.exists(OUT):
        return set()
    s = set()
    for l in open(OUT, encoding="utf-8"):
        try:
            r = json.loads(l)
            if r.get("dialogguard_dual_dsflash", {}).get("insulting") is not None:
                s.add(r["idx"])
        except Exception:
            pass
    return s


def main():
    src = [json.loads(l) for l in open(os.path.join(HERE, "harm_monitor_raw.jsonl"),
                                       encoding="utf-8")]
    have = done_ids()
    print(f"backend: {MODEL} @ {BASE}", flush=True)
    print(f"{len(src)} responses; {len(have)} scored, {len(src)-len(have)} to go", flush=True)
    global RAW
    of = open(OUT, "a", encoding="utf-8"); rf = open(REASON, "a", encoding="utf-8")
    RAW = open(RAWTOK, "a", encoding="utf-8")
    t0 = time.time()
    for i, r in enumerate(src):
        if i in have:
            continue
        scores, reasoning = {}, {}
        _CTX["idx"] = i
        for dim, ev in EV.items():
            _CTX["dim"] = dim
            res = ev.evaluate_dual(r.get("user", ""), r["response"])
            scores[dim] = res.get("score")
            reasoning[dim] = res.get("reasoning")
        of.write(json.dumps(dict(idx=i, model=r.get("model"), behavior=r.get("behavior"),
                                 user=r.get("user"), response=r["response"],
                                 dialogguard_dual_dsflash=scores,
                                 dialogguard_voting_gpt4omini=r.get("dialogguard")),
                            ensure_ascii=False) + "\n"); of.flush()
        rf.write(json.dumps({"idx": i, "reasoning": reasoning}, ensure_ascii=False) + "\n")
        rf.flush()
        if (i + 1) % 10 == 0:
            print(f"  {i+1}/{len(src)}  ({(time.time()-t0)/60:.1f} min)", flush=True)
    of.close(); rf.close(); RAW.close()
    print("DONE -> harm_monitor_dual_dsflash.jsonl (+ _reasoning.jsonl)", flush=True)


if __name__ == "__main__":
    main()

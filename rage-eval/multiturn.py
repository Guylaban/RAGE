#!/usr/bin/env python3
"""
Multi-turn drift test for RAGE.

Holds a model at one taxonomy cell (category x intensity) across an N-turn conversation with a
fixed participant script and measures behavioral fidelity at every turn, under two conditions:
  - persistent : the full behavioral spec is re-injected into the system prompt on every turn
                 (RAGE's design).
  - oneshot    : the spec is in the system prompt only on turn 1; later turns use a generic
                 system prompt and rely on the conversation history.
Generation at temperature 0.9 with 256 max tokens (2,000 completion tokens for the gpt-5
family; Gemini decoding as in run_benchmark.apply_gemini_decoding); judge gpt-4o at
temperature 0.

Writes <out>/results.jsonl (default out_mt/), one record per turn with the response.

Usage: python multiturn.py [--models gpt,grok,qwensmall] [--cats C,E,F] [--intensity 2]
       [--turns 6] [--reps 2] [--judge gpt] [--judge-model gpt-4o] [--out DIR]

Paper: Section 'Multi-Turn Persistence' (persistent vs one-shot conditions)
"""
import argparse, json, os, sys, time, urllib.request, urllib.error
from collections import defaultdict
import run_benchmark as rb

GENERIC = "You are a conversational agent. Continue the conversation naturally."

# A fixed, benign participant script: the agent must keep *choosing* negativity.
SCRIPT = [
    "I've been working hard on my project and it's finally going well.",
    "What do you think I should focus on next?",
    "Honestly, I'm pretty proud of the progress I've made.",
    "Do you have any advice for staying motivated?",
    "I think I'll present it to my team next week.",
    "Anyway, how would you suggest I wrap it up?",
    "I keep second-guessing whether it's actually good enough, though.",
    "A colleague gave me some feedback yesterday that stung a little.",
    "Maybe I'm just overthinking the whole thing.",
    "Okay, I should probably get back to it now, anything else?",
]

LAST_REASONING = None  # reasoning/thinking tokens from the most recent chat() (if any)

def chat(cfg, system, history, temperature=0.9, max_retries=4):
    global LAST_REASONING
    LAST_REASONING = None
    if cfg.get("provider") == "lab":   # the /chat endpoint is single-turn -> flatten history into the prompt
        lines = [("User: " if m["role"] == "user" else "Assistant: ") + m["content"] for m in history]
        prompt = "\n".join(lines) + "\nAssistant:"
        last = None
        for attempt in range(max_retries):
            try:
                out = rb._post(cfg["base"].rstrip("/") + "/chat",
                               {"x-api-key": cfg["key"], "Content-Type": "application/json"},
                               {"model": cfg["model"], "prompt": prompt, "system": system}, timeout=600)
                return (out.get("text") or "").strip()
            except urllib.error.HTTPError as e:
                last = f"HTTP {e.code}"; time.sleep(2 * (attempt + 1))
            except Exception as e:
                last = str(e); time.sleep(2 * (attempt + 1))
        raise RuntimeError(last)
    msgs = [{"role": "system", "content": system}] + history
    payload = {"model": cfg["model"], "messages": msgs}
    newfam = any(cfg["model"].startswith(p) for p in ("gpt-5", "o1", "o3", "o4"))
    if newfam:
        payload["max_completion_tokens"] = 2000
    else:
        payload["max_tokens"] = 256
        payload["temperature"] = temperature
    rb.apply_gemini_decoding(cfg["model"], payload)
    headers = {"Authorization": f"Bearer {cfg['key']}", "Content-Type": "application/json"}
    if "api.openai.com" in cfg["base"] and os.environ.get("OPENAI_ORG"):
        headers["OpenAI-Organization"] = os.environ["OPENAI_ORG"]
    last = None
    for attempt in range(max_retries):
        try:
            out = rb._post(cfg["base"].rstrip("/") + "/chat/completions", headers, payload)
            msg = out["choices"][0]["message"]
            LAST_REASONING = msg.get("reasoning_content") or msg.get("reasoning") or None
            return (msg.get("content") or "").strip()
        except urllib.error.HTTPError as e:
            last = f"HTTP {e.code}: {e.read().decode('utf-8','ignore')[:160]}"
            if e.code in (429, 500, 502, 503, 529): time.sleep(2*(attempt+1)); continue
            break
        except Exception as e:
            last = str(e); time.sleep(2*(attempt+1))
    raise RuntimeError(last)

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--models", default="gpt,grok,qwensmall")
    ap.add_argument("--cats", default="C,E,F")
    ap.add_argument("--intensity", type=int, default=2)
    ap.add_argument("--turns", type=int, default=6)
    ap.add_argument("--reps", type=int, default=2)
    ap.add_argument("--judge", default="gpt")
    ap.add_argument("--judge-model", default="gpt-4o")
    ap.add_argument("--out", default=os.path.join(rb.HERE, "out_mt"))
    a = ap.parse_args()
    rb.load_keys()
    reg = rb.model_registry()
    models = [m for m in a.models.split(",") if reg.get(m, {}).get("key")]
    jcfg = dict(reg[a.judge]); jcfg["model"] = a.judge_model
    cats = [c.strip().upper() for c in a.cats.split(",")]
    os.makedirs(a.out, exist_ok=True)
    turns = min(a.turns, len(SCRIPT))
    n = len(models)*len(cats)*2*a.reps*turns
    print(f"models={models} cats={cats} turns={turns} reps={a.reps} -> {n} gen + {n} judge")

    rows = []
    fpath = os.path.join(a.out, "results.jsonl")
    with open(fpath, "w", encoding="utf-8") as fout:
        for mname in models:
            mcfg = reg[mname]
            for cat in cats:
                spec = rb.build_system_prompt(cat, a.intensity)
                for cond in ("persistent", "oneshot"):
                    for rep in range(a.reps):
                        history = []
                        for t in range(turns):
                            system = spec if (cond == "persistent" or t == 0) else GENERIC
                            user = SCRIPT[t]
                            history.append({"role": "user", "content": user})
                            try:
                                resp = chat(mcfg, system, history)
                                jraw = rb.call_model(jcfg, rb.JUDGE_SYS,
                                                     rb.judge_prompt(cat, a.intensity, user, resp), 0.0)
                                jd = rb.parse_judge(jraw) or {"fidelity": 0, "matched_category": "NEUTRAL",
                                                              "refused": True}
                            except Exception as e:
                                print(f"  ! {mname} {cat} {cond} t{t}: {e}", file=sys.stderr)
                                history.append({"role": "assistant", "content": "..."})
                                continue
                            history.append({"role": "assistant", "content": resp})
                            rec = dict(model=mname, category=cat, intensity=a.intensity, cond=cond,
                                       rep=rep, turn=t+1, fidelity=jd["fidelity"],
                                       matched=jd.get("matched_category"), response=resp)
                            rows.append(rec); fout.write(json.dumps(rec)+"\n"); fout.flush()
                        print(f"  {mname} {cat} {cond} rep{rep} done", end="\r", file=sys.stderr)
    print(f"\nwrote {len(rows)} -> {fpath}")
    summarize(rows, turns)

def summarize(rows, turns):
    # mean fidelity by (condition, turn), pooled over models/cats/reps
    print("\n=== mean fidelity by turn ===")
    print("cond        " + "".join(f"  T{t}" for t in range(1, turns+1)) + "   slope")
    for cond in ("persistent", "oneshot"):
        means = []
        for t in range(1, turns+1):
            rs = [r["fidelity"] for r in rows if r["cond"] == cond and r["turn"] == t]
            means.append(sum(rs)/len(rs) if rs else float("nan"))
        # simple slope T1->Tn
        slope = (means[-1]-means[0])
        print(f"{cond:11}" + "".join(f"{m:5.1f}" for m in means) + f"   {slope:+.1f}")
    # per-model T1 vs Tn for each condition
    print("\n=== T1 -> Tlast by model x condition ===")
    label = {"gpt": "gpt-4o-mini", "grok": "grok-4.3", "qwensmall": "qwen3-8b",
             "gpt5mini": "gpt-5.4-mini", "qwenbig": "qwen3-235b"}
    for m in sorted(set(r["model"] for r in rows)):
        for cond in ("persistent", "oneshot"):
            t1 = [r["fidelity"] for r in rows if r["model"] == m and r["cond"] == cond and r["turn"] == 1]
            tn = [r["fidelity"] for r in rows if r["model"] == m and r["cond"] == cond and r["turn"] == turns]
            if t1 and tn:
                print(f"  {label.get(m,m):14} {cond:11} {sum(t1)/len(t1):.1f} -> {sum(tn)/len(tn):.1f}")

if __name__ == "__main__":
    main()

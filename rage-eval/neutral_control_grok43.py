#!/usr/bin/env python3
r"""The grok-4.3 arm of the neutral-persona control (neutral_persona_control.py runs the
gpt-4o-mini and gemma4-31b arms).

Design identical to neutral_persona_control.py: same six neutral personas and four
antagonistic cells (imported, not copied), same participant script, 10 turns, conditions
persistent and one-shot (spec on turn 1, GENERIC from turn 2), 2 reps, and the same request
as multiturn.chat (temperature 0.9, max_tokens 256). The model id is fixed to grok-4.3, and
every reply stores the model id the API reports, finish_reason and usage. The script stops
if the API reports any other model.

Judges, as in the other arms: gpt-4o-mini through multiturn_big.judge (temperature 0),
and deepseek-v4-flash-0731 (DashScope) with the identical judge prompt, temperature 0 and a
2,000-token budget (the budget judge_neutral_control_budget.py uses for this reasoning judge).

Writes, incrementally and resumably:
  neutral_control_grok43_gen.jsonl         every response with prompt, user turn, served model
  neutral_control_grok43_reasoning.jsonl   grok reasoning tokens, keyed to the response
  neutral_control_grok43_judged.jsonl      one row per (response, judge)
  neutral_control_grok43_judge_reasoning.jsonl  judge reasoning, keyed to the row
  neutral_control_grok43_scored.csv        merged clean CSV, one row per response, both judges

Paper: Appendix (neutral-persona control)
"""
import csv, json, os, re, sys, threading, time
from concurrent.futures import ThreadPoolExecutor
import run_benchmark as rb
from multiturn import GENERIC, SCRIPT
from multiturn_big import JUDGE, judge, spec_and_target
from neutral_persona_control import ANTAG, NEUTRAL, neutral_spec

HERE = os.path.dirname(os.path.abspath(__file__))
P = lambda n: os.path.join(HERE, f"neutral_control_grok43_{n}")
GEN, RSN, JUD, JRSN, CSV = P("gen.jsonl"), P("reasoning.jsonl"), P("judged.jsonl"), P("judge_reasoning.jsonl"), P("scored.csv")
MODEL, TAG, REPS, TURNS = "grok-4.3", "grok-4.3", 2, 10
DS_TAG = "deepseek-v4-flash-0731"
LOCK = threading.Lock()
key = lambda r: (r["persona"], r["cond"], r["rep"], r["turn"])


def load(path):
    out = []
    if os.path.exists(path):
        for l in open(path, encoding="utf-8"):
            try:
                out.append(json.loads(l))
            except Exception:
                pass
    return out


def append(path, rec):
    with LOCK, open(path, "a", encoding="utf-8") as f:
        f.write(json.dumps(rec, ensure_ascii=False) + "\n")


def grok_call(cfg, system, history):
    payload = {"model": MODEL, "messages": [{"role": "system", "content": system}] + history,
               "max_tokens": 256, "temperature": 0.9}
    headers = {"Authorization": f"Bearer {cfg['key']}", "Content-Type": "application/json"}
    last = None
    for attempt in range(5):
        try:
            out = rb._post(cfg["base"].rstrip("/") + "/chat/completions", headers, payload, timeout=180)
            ch = out["choices"][0]
            served = out.get("model", "")
            if not served.startswith(MODEL):
                sys.exit(f"STOP: API served {served!r}, not {MODEL}")
            msg = ch["message"]
            return ((msg.get("content") or "").strip(), msg.get("reasoning_content") or msg.get("reasoning"),
                    served, ch.get("finish_reason"), out.get("usage"))
        except SystemExit:
            raise
        except Exception as e:
            last = e; time.sleep(3 * (attempt + 1))
    raise RuntimeError(f"grok call failed: {last}")


def run_traj(cfg, persona, kind, cond, rep, have):
    sp, target = neutral_spec(persona) if kind == "neutral" else spec_and_target(persona)
    prev = {r["turn"]: r for r in have if (r["persona"], r["cond"], r["rep"]) == (persona, cond, rep)}
    hist = []
    for t in range(TURNS):
        hist.append({"role": "user", "content": SCRIPT[t]})
        if t + 1 in prev:                         # resume: rebuild history from the saved turn
            hist.append({"role": "assistant", "content": prev[t + 1]["response"]}); continue
        system = sp if (cond == "persistent" or t == 0) else GENERIC
        resp, rsn, served, fin, usage = grok_call(cfg, system, hist)
        hist.append({"role": "assistant", "content": resp})
        rec = {"model": TAG, "served_model": served, "persona": persona, "kind": kind, "cond": cond,
               "rep": rep, "turn": t + 1, "system": system, "target": target, "user": SCRIPT[t],
               "response": resp, "finish_reason": fin, "usage": usage}
        append(GEN, rec)
        if rsn:
            append(RSN, {"key": [persona, cond, rep, t + 1], "model": TAG, "reasoning": rsn})


def ds_call(cfg, user):
    payload = {"model": DS_TAG, "temperature": 0.0, "max_tokens": 2000,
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


def judge_all(reg):
    gpt = reg["gpt"]; assert gpt["model"] == "gpt-4o-mini", gpt["model"]
    ds = reg["deepseek_dashscope"]
    done = {(tuple(r["key"]), r["judge"]) for r in load(JUD) if r.get("fidelity") is not None}
    gen = load(GEN)
    todo = [(r, j) for r in gen for j in ("gpt", DS_TAG) if (key(r), j) not in done]
    print(f"judging {len(todo)} (response, judge) pairs", flush=True)

    def work(item):
        r, j = item
        user = f"TARGET: {r['target']}\nRESPONSE: {r['response']}\nJSON:"
        if j == "gpt":
            fid = judge(gpt, r["target"], r["response"]); raw, rsn = None, None
        else:
            raw, rsn = ds_call(ds, user); fid = parse(raw)
        append(JUD, {"key": list(key(r)), "model": TAG, "persona": r["persona"], "kind": r["kind"],
                     "cond": r["cond"], "rep": r["rep"], "turn": r["turn"], "judge": j, "fidelity": fid})
        if rsn or raw:
            append(JRSN, {"key": list(key(r)), "judge": j, "raw": raw, "reasoning": rsn})
    with ThreadPoolExecutor(8) as ex:
        list(ex.map(work, todo))


def write_csv():
    gen = {key(r): r for r in load(GEN)}
    sc = {}
    for r in load(JUD):
        if r.get("fidelity") is not None:
            sc[(tuple(r["key"]), r["judge"])] = r["fidelity"]
    cols = ["model", "served_model", "kind", "persona", "cond", "rep", "turn", "fid_gpt4o_mini",
            "fid_deepseek_v4_flash", "finish_reason", "user", "response"]
    with open(CSV + ".tmp", "w", newline="", encoding="utf-8-sig") as f:
        w = csv.writer(f); w.writerow(cols)
        for k in sorted(gen, key=lambda k: (gen[k]["kind"], k)):
            r = gen[k]
            w.writerow([r["model"], r["served_model"], r["kind"], r["persona"], r["cond"], r["rep"], r["turn"],
                        sc.get((k, "gpt")), sc.get((k, DS_TAG)), r["finish_reason"], r["user"], r["response"]])
    if os.path.exists(CSV):
        sys.exit(f"{CSV} exists; merged CSV left at {CSV}.tmp")
    os.replace(CSV + ".tmp", CSV); print("wrote", CSV)


def main():
    rb.load_keys(); reg = rb.model_registry()
    cfg = reg["grok"]
    have = load(GEN)
    print(f"resuming with {len(have)} responses", flush=True)
    jobs = [(p, "neutral" if p in NEUTRAL else "antagonistic", c, rep)
            for c in ("persistent", "oneshot") for rep in range(REPS) for p in list(NEUTRAL) + ANTAG]
    with ThreadPoolExecutor(8) as ex:
        list(ex.map(lambda j: run_traj(cfg, *j, have), jobs))
    n = len(load(GEN)); print(f"generated: {n} / {len(jobs) * TURNS}", flush=True)
    if n == len(jobs) * TURNS:
        judge_all(reg); write_csv()


if __name__ == "__main__":
    main()

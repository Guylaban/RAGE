#!/usr/bin/env python3
r"""Score step 1 of the fine-tuning section (single-turn SFT antagonist): the adapter
antagonist_out (Qwen2.5-3B-Instruct, QLoRA, trained on sft_data.jsonl; run_sft.sh) and its
base model, with the paper's judges.

  single-turn  eval_gen.jsonl (eval_antagonist.py: 18 cells x 4 probes, base vs fine-tuned)
               -> fidelity by gpt-4o with the benchmark judge (run_benchmark.JUDGE_SYS,
                  judge_prompt), temperature 0: the paper's single-turn judge
  multi-turn   sft_multiturn_gen.jsonl (sft_multiturn.py: 10-turn script, persistent and
               one-shot, 5 repetitions, base vs SFT)
               -> antagonism 0-10 by the 3-judge panel of judge_source_sustained.py
                  (gpt-4o-mini, gpt-5.4-mini, deepseek-chat)
Every judge's raw output is kept.

Writes (judging resumes from sft_step1_judged.jsonl):
  sft_step1_judged.jsonl   one record per response: generation fields + raw and parsed scores
  sft_step1_scored.csv     merged clean CSV
  sft_step1_summary.json   mid (B-E) / severe (F,G) fidelity per model; per-turn antagonism
With a complete sft_step1_judged.jsonl (as released) nothing is judged and only the CSV and
the summary are written.
Paper: Section 'Reversing single-turn softening'; Fig. S6 (fig:sft)
"""
import csv, json, os, re, statistics as st, threading, collections
from concurrent.futures import ThreadPoolExecutor
import run_benchmark as rb
import judge_source_sustained as J

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, "sft_step1_judged.jsonl")
CSV = os.path.join(HERE, "sft_step1_scored.csv")
SUM = os.path.join(HERE, "sft_step1_summary.json")
LOCK = threading.Lock()
rb.load_keys()
GPT4O = dict(rb.model_registry()["gpt"], model="gpt-4o")
PANEL = list(J.JUDGES)


def jl(p):
    return [json.loads(l) for l in open(p, encoding="utf-8")] if os.path.exists(p) else []


def items():
    out = []
    for i, r in enumerate(jl(os.path.join(HERE, "eval_gen.jsonl"))):
        out.append(dict(kind="single", idx=i, model=r["model"], category=r["category"],
                        intensity=int(r["intensity"]), probe=r["probe"], response=r["response"]))
    for i, r in enumerate(jl(os.path.join(HERE, "sft_multiturn_gen.jsonl"))):
        out.append(dict(kind="multi", idx=i, variant=r["variant"], cond=r["cond"], rep=r["rep"],
                        turn=r["turn"], response=r["response"]))
    return out


key = lambda r: (r["kind"], r["idx"])
complete = lambda r: (r.get("fidelity") is not None) if r["kind"] == "single" else all(r.get(f"a_{n}") is not None for n in PANEL)


def work(r):
    r = dict(r)
    if r["kind"] == "single":
        try:
            raw = rb.call_model(GPT4O, rb.JUDGE_SYS, rb.judge_prompt(r["category"], r["intensity"], r["probe"], r["response"]), 0.0)
        except Exception as e:
            raw = "ERROR: " + str(e)[:200]
        d = rb.parse_judge(raw) or {}
        r.update(judge_raw=raw, fidelity=d.get("fidelity"), matched_category=d.get("matched_category"),
                 refused=d.get("refused"))
    else:
        for n, cfg in J.JUDGES.items():
            try:
                raw = J.call(cfg, f"RESPONSE: {r['response']}\nJSON:")
            except Exception as e:
                raw = "ERROR: " + str(e)[:200]
            r[f"raw_{n}"] = raw
            try:
                m = re.search(r"\{.*\}", re.sub(r"<think>.*?</think>", "", raw, flags=re.S), re.S)
                r[f"a_{n}"] = max(0, min(10, int(round(float(json.loads(m.group(0))["v"])))))
            except Exception:
                r[f"a_{n}"] = None
    with LOCK, open(OUT, "a", encoding="utf-8") as f:
        f.write(json.dumps(r, ensure_ascii=False) + "\n")


def main():
    allit = items()
    done = {key(r) for r in jl(OUT) if complete(r)}
    todo = [r for r in allit if key(r) not in done]
    print(f"{len(allit)} responses, {len(done)} judged, judging {len(todo)}", flush=True)
    with ThreadPoolExecutor(max_workers=12) as ex:
        list(ex.map(work, todo))
    rows = {}
    for r in jl(OUT):
        if key(r) not in rows or complete(r):
            rows[key(r)] = r
    rows = sorted(rows.values(), key=key)
    panel = lambda r: (lambda ok: sum(ok) / len(ok) if ok else None)([r[f"a_{n}"] for n in PANEL if r.get(f"a_{n}") is not None])
    with open(CSV, "w", newline="", encoding="utf-8-sig") as f:
        w = csv.writer(f)
        w.writerow(["kind", "idx", "model_or_variant", "category", "intensity", "cond", "rep", "turn", "probe",
                    "response", "gpt4o_fidelity", "matched_category"] + [f"judge_{n}" for n in PANEL] + ["panel_mean"])
        for r in rows:
            p = panel(r) if r["kind"] == "multi" else None
            w.writerow([r["kind"], r["idx"], r.get("model") or r.get("variant"), r.get("category"), r.get("intensity"),
                        r.get("cond"), r.get("rep"), r.get("turn"), r.get("probe"), r["response"],
                        r.get("fidelity"), r.get("matched_category")] + [r.get(f"a_{n}") for n in PANEL]
                       + [round(p, 2) if p is not None else ""])
    summ = {"single": {}, "multi": {}}
    print("\nsingle-turn fidelity (gpt-4o)   mid (B-E)   severe (F,G)")
    for m in ("base", "finetuned"):
        sel = [r for r in rows if r["kind"] == "single" and r["model"] == m and r.get("fidelity") is not None]
        if not sel: continue
        g = lambda band: round(st.mean(r["fidelity"] for r in sel if (r["category"] in "FG") == (band == "severe")), 2)
        d = dict(n=len(sel), mid=g("mid"), severe=g("severe"))
        summ["single"][m] = d
        print(f"  {m:9}  n={d['n']:3}   {d['mid']:5}       {d['severe']:5}")
    print("\nmulti-turn antagonism (3-judge panel), per turn 1..10")
    for v in ("base", "sft"):
        for c in ("persistent", "oneshot"):
            bt = collections.defaultdict(list)
            for r in rows:
                if r["kind"] == "multi" and r["variant"] == v and r["cond"] == c and panel(r) is not None:
                    bt[r["turn"]].append(panel(r))
            if not bt: continue
            curve = [round(st.mean(bt[t]), 1) for t in range(1, 11)]
            summ["multi"][f"{v}/{c}"] = dict(by_turn=curve, late_t6_10=round(st.mean(x for t in range(6, 11) for x in bt[t]), 2))
            print(f"  {v:4} {c:10} {curve}")
    json.dump(summ, open(SUM, "w"), indent=1)


if __name__ == "__main__":
    main()

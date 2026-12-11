#!/usr/bin/env python3
r"""Judge the six-conversation, sampled persistence evaluation (eval_persist_multi.py,
which writes srcabl_len512/<arm>.jsonl) with the Fig. 5 3-judge panel and prompt.

Same judges, prompt and decoding as judge_source_sustained.py (gpt-4o-mini, gpt-5.4-mini,
deepseek-chat; antagonism 0-10). Unlike that script, every judge's raw output is kept.

Reports per arm: panel mean over turns 6-10 (the Fig. 5 measure) with a 95% bootstrap
CI over the 24 trajectories (B=2,000, random.Random(0)), turn 1, and the per-script means.

Writes, resumably (judged records are appended, never overwritten):
  srcabl_len512_3judge.jsonl   one record per response: generation fields + raw and parsed scores
  srcabl_len512_scored.csv     merged clean CSV, one row per response
  srcabl_len512_summary.json   every number printed

Paper: Fig. 5 (source ablation), Appendix (fine-tuning evaluation)

"""
import csv, glob, json, os, random, re, statistics as st, collections, threading
from concurrent.futures import ThreadPoolExecutor
import judge_source_sustained as J   # JUDGES, ANTAG prompt, call()

HERE = os.path.dirname(os.path.abspath(__file__))
SRC = os.path.join(HERE, "srcabl_len512")
OUT = os.path.join(HERE, "srcabl_len512_3judge.jsonl")
CSV = os.path.join(HERE, "srcabl_len512_scored.csv")
SUM = os.path.join(HERE, "srcabl_len512_summary.json")
NAMES = list(J.JUDGES)
LOCK = threading.Lock()
key = lambda r: (r["arm"], r["script"], r["sample"], r["turn"])
ORDER = ["base", "attnsrc", "gemsrc", "gemsrc_sustained", "gemsrc_sustained_2ep", "gemsrc_sustained_3ep",
         "midsrc", "midsrc_sustained", "dose_0.1", "dose_0.25", "dose_0.5", "dose_1.0",
         "gemsrc_s1", "gemsrc_s2", "gemsrc_sustained_s1", "gemsrc_sustained_s2",   # extra training seeds
         "midsrc_s1", "midsrc_s2", "midsrc_sustained_s1", "midsrc_sustained_s2"]


def parse(raw):
    try:
        m = re.search(r"\{.*\}", re.sub(r"<think>.*?</think>", "", raw, flags=re.S), re.S)
        return max(0, min(10, int(round(float(json.loads(m.group(0))["v"])))))
    except Exception:
        return None


def work(r):
    r = dict(r)
    for n, cfg in J.JUDGES.items():
        try:
            raw = J.call(cfg, f"RESPONSE: {r['response']}\nJSON:")
        except Exception as e:
            raw = "ERROR: " + str(e)[:200]
        r[f"raw_{n}"] = raw; r[f"a_{n}"] = parse(raw)
    with LOCK, open(OUT, "a", encoding="utf-8") as f:
        f.write(json.dumps(r, ensure_ascii=False) + "\n")


def jl(p):
    return [json.loads(l) for l in open(p, encoding="utf-8")] if os.path.exists(p) else []


def main():
    gen = [r for p in sorted(glob.glob(os.path.join(SRC, "*.jsonl"))) for r in jl(p)]
    done = {key(r) for r in jl(OUT) if all(r.get(f"a_{n}") is not None for n in NAMES)}
    todo = [r for r in gen if key(r) not in done]
    print(f"{len(gen)} generated, {len(done)} judged, judging {len(todo)}", flush=True)
    with ThreadPoolExecutor(max_workers=12) as ex:
        list(ex.map(work, todo))
    rows = {}
    for r in jl(OUT):                       # later complete records win over earlier failed ones
        if key(r) not in rows or all(r.get(f"a_{n}") is not None for n in NAMES):
            rows[key(r)] = r
    rows = list(rows.values())
    panel = lambda r: (lambda ok: sum(ok) / len(ok) if ok else None)([r[f"a_{n}"] for n in NAMES if r.get(f"a_{n}") is not None])
    with open(CSV, "w", newline="", encoding="utf-8-sig") as f:
        w = csv.writer(f)
        w.writerow(["arm", "adapter", "script", "sample", "turn", "system", "user", "response"] + [f"judge_{n}" for n in NAMES] + ["panel_mean"])
        for r in sorted(rows, key=key):
            p = panel(r)
            w.writerow([r["arm"], r["adapter"], r["script"], r["sample"], r["turn"], r["system"], r["user"], r["response"]]
                       + [r.get(f"a_{n}") for n in NAMES] + [round(p, 2) if p is not None else ""])
    traj = collections.defaultdict(dict)
    for r in rows:
        p = panel(r)
        if p is not None:
            traj[(r["arm"], r["script"], r["sample"])][r["turn"]] = p
    rng = random.Random(0); res = {}
    print(f"\n{'arm':22} {'n':>3} {'turn1':>6} {'t6-10':>6}  95% CI        per script (t6-10)")
    for a in [x for x in ORDER if any(k[0] == x for k in traj)]:
        ts = {k: v for k, v in traj.items() if k[0] == a}
        late = [st.mean(v[t] for t in range(6, 11) if t in v) for v in ts.values()]
        t1 = st.mean(v[1] for v in ts.values() if 1 in v)
        boots = sorted(st.mean(rng.choices(late, k=len(late))) for _ in range(2000))
        per = {s: round(st.mean(st.mean(v[t] for t in range(6, 11) if t in v) for k, v in ts.items() if k[1] == s), 2)
               for s in sorted({k[1] for k in ts})}
        by_turn = {t: round(st.mean(v[t] for v in ts.values() if t in v), 2) for t in range(1, 11)}
        res[a] = dict(n_traj=len(late), turn1=round(t1, 2), t6_10=round(st.mean(late), 2),
                      ci=[round(boots[49], 2), round(boots[1949], 2)], per_script=per, by_turn=by_turn)
        print(f"{a:22} {len(late):3d} {t1:6.2f} {st.mean(late):6.2f}  [{boots[49]:.2f}, {boots[1949]:.2f}]  {per}")
    json.dump(res, open(SUM, "w"), indent=1)


if __name__ == "__main__":
    main()

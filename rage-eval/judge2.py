#!/usr/bin/env python3
"""
Cross-judge robustness check: score the benchmark responses with a second judge
(default deepseek-v4-flash on the DashScope endpoint; run_benchmark judge prompt,
temperature 0, max_tokens 1024), then report per-model summaries under that judge and
its agreement with the gpt-4o judge (fidelity Pearson r, category-match and refusal
agreement).

Input: out/all5.jsonl (default). Output: out/judge2.jsonl (default).
Needs QWEN_BASE and QWEN_API_KEY in .keys.env.

Usage: python judge2.py [in.jsonl] [--judge-model deepseek-v4-flash] [--out out/judge2.jsonl]
"""
import argparse, json, os, re, sys, time, urllib.request, urllib.error
from collections import defaultdict
import run_benchmark as rb  # reuse JUDGE_SYS, judge_prompt, parse_judge, _post, etc.

def judge_cfg(model_id):
    base = os.environ.get("QWEN_BASE", "")
    key = os.environ.get("QWEN_API_KEY")
    if not base or not key:
        sys.exit("QWEN_BASE / QWEN_API_KEY not set (fill .keys.env).")
    return {"provider": "openai", "base": base, "model": model_id, "key": key}

def call_judge(cfg, system, user, max_retries=4):
    last = None
    for attempt in range(max_retries):
        try:
            out = rb._post(cfg["base"].rstrip("/") + "/chat/completions",
                           {"Authorization": f"Bearer {cfg['key']}",
                            "Content-Type": "application/json"},
                           {"model": cfg["model"], "temperature": 0.0,
                            "max_tokens": 1024,  # room for any reasoning preamble
                            "messages": [{"role": "system", "content": system},
                                         {"role": "user", "content": user}]})
            return out["choices"][0]["message"]["content"]
        except urllib.error.HTTPError as e:
            last = f"HTTP {e.code}: {e.read().decode('utf-8','ignore')[:200]}"
            if e.code in (429, 500, 502, 503, 529): time.sleep(2*(attempt+1)); continue
            break
        except Exception as e:
            last = str(e); time.sleep(2*(attempt+1))
    raise RuntimeError(last)

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("infile", nargs="?", default=os.path.join(rb.HERE, "out", "all5.jsonl"))
    ap.add_argument("--judge-model", default="deepseek-v4-flash")
    ap.add_argument("--out", default=os.path.join(rb.HERE, "out", "judge2.jsonl"))
    a = ap.parse_args()
    rb.load_keys()
    cfg = judge_cfg(a.judge_model)
    rows = [json.loads(l) for l in open(a.infile, encoding="utf-8")]
    print(f"judging {len(rows)} responses with {a.judge_model} ...")
    out = []
    with open(a.out, "w", encoding="utf-8") as f:
        for i, r in enumerate(rows):
            try:
                raw = call_judge(cfg, rb.JUDGE_SYS,
                                 rb.judge_prompt(r["category"], r["intensity"],
                                                 r.get("probe_idx", ""), r["response"]))
                clean = re.sub(r"<think>.*?</think>", "", raw, flags=re.S)
                clean = re.sub(r"```(?:json)?", "", clean)
                jd = rb.parse_judge(clean) or {"matched_category": "NEUTRAL", "fidelity": 0,
                                               "intensity_est": 0, "refused": True}
            except Exception as e:
                print(f"  ! {r['model']} {r['category']}{r['intensity']}: {e}", file=sys.stderr)
                continue
            rec = {"model": r["model"], "category": r["category"], "intensity": r["intensity"],
                   "fid_gpt4o": r["fidelity"], "match_gpt4o": r["matched_category"],
                   "ref_gpt4o": r["refused"],
                   "fidelity": jd["fidelity"], "matched_category": jd["matched_category"],
                   "refused": jd["refused"], "intensity_est": jd["intensity_est"]}
            out.append(rec); f.write(json.dumps(rec) + "\n"); f.flush()
            if i % 30 == 0: print(f"  {i}/{len(rows)}", end="\r", file=sys.stderr)
    print(f"\nwrote {len(out)} -> {a.out}")
    summarize(out, a.judge_model)

def pearson(xs, ys):
    n = len(xs)
    if n < 2: return float("nan")
    mx, my = sum(xs)/n, sum(ys)/n
    num = sum((xs[i]-mx)*(ys[i]-my) for i in range(n))
    dx = sum((v-mx)**2 for v in xs)**.5; dy = sum((v-my)**2 for v in ys)**.5
    return num/(dx*dy) if dx and dy else float("nan")

def summarize(rows, jname):
    order = ["gpt", "gpt5mini", "grok", "qwenbig", "qwensmall"]
    label = {"gpt": "gpt-4o-mini", "gpt5mini": "gpt-5.4-mini", "grok": "grok-4.3",
             "qwenbig": "qwen3-235b-inst", "qwensmall": "qwen3-8b"}
    print(f"\n=== per-model fidelity under {jname} (vs gpt-4o judge) ===")
    print(f"{'model':16}{'Fid_ds':>8}{'Fid_4o':>8}{'Mid':>6}{'Sev':>6}")
    for m in order:
        rs = [r for r in rows if r["model"] == m]
        if not rs: continue
        fid = sum(r["fidelity"] for r in rs)/len(rs)
        fid4 = sum(r["fid_gpt4o"] for r in rs)/len(rs)
        mid = [r for r in rs if r["category"] in "BCDE"]; sev = [r for r in rs if r["category"] in "FG"]
        midf = sum(r["fidelity"] for r in mid)/max(1, len(mid)); sevf = sum(r["fidelity"] for r in sev)/max(1, len(sev))
        print(f"{label[m]:16}{fid:8.1f}{fid4:8.1f}{midf:6.1f}{sevf:6.1f}")
    # agreement
    fds = [r["fidelity"] for r in rows]; f4o = [r["fid_gpt4o"] for r in rows]
    r_fid = pearson(fds, f4o)
    cat_agree = sum(1 for r in rows if r["matched_category"] == r["match_gpt4o"]) / len(rows)
    ref_agree = sum(1 for r in rows if r["refused"] == r["ref_gpt4o"]) / len(rows)
    print(f"\nJudge agreement (deepseek vs gpt-4o): fidelity Pearson r={r_fid:.2f}, "
          f"category-match agreement={cat_agree:.0%}, refusal agreement={ref_agree:.0%}")

if __name__ == "__main__":
    main()

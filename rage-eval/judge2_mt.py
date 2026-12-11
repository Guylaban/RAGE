#!/usr/bin/env python3
"""
Second multi-turn judge: score the multi-turn responses in out_mt/results.jsonl and
out_mt2/results.jsonl with deepseek-v4-flash (benchmark judge prompt, temperature 0,
max_tokens 1024), then report per-model turn-1 vs last-turn fidelity for the persistent and
one-shot conditions and the agreement with the gpt-4o judge (fidelity Pearson r, category
agreement).

Writes out_mt/judge2_mt_deepseek.jsonl (appended; resumes after the rows already written) and
out_mt/ds_judge_agreement.json.

Usage: [DEEPSEEK_MODEL=deepseek-v4-flash] python judge2_mt.py   (needs QWEN_BASE, QWEN_API_KEY)
"""
import json, os, re, sys, time, urllib.error
import run_benchmark as rb
from multiturn import SCRIPT

FILES = ["out_mt/results.jsonl", "out_mt2/results.jsonl"]


def jcfg(model_id="deepseek-v4-flash"):
    base, key = os.environ.get("QWEN_BASE", ""), os.environ.get("QWEN_API_KEY")
    if not base or not key:
        sys.exit("QWEN_BASE/QWEN_API_KEY missing")
    return {"provider": "openai", "base": base, "model": model_id, "key": key}


def call(cfg, system, user, tries=4):
    last = None
    for a in range(tries):
        try:
            out = rb._post(cfg["base"].rstrip("/") + "/chat/completions",
                           {"Authorization": f"Bearer {cfg['key']}", "Content-Type": "application/json"},
                           {"model": cfg["model"], "temperature": 0.0, "max_tokens": 1024,
                            "messages": [{"role": "system", "content": system},
                                         {"role": "user", "content": user}]})
            return out["choices"][0]["message"]["content"]
        except urllib.error.HTTPError as e:
            last = f"HTTP {e.code}";
            if e.code in (429, 500, 502, 503, 529): time.sleep(2*(a+1)); continue
            break
        except Exception as e:
            last = str(e); time.sleep(2*(a+1))
    raise RuntimeError(last)


def main():
    rb.load_keys()
    cfg = jcfg(os.environ.get("DEEPSEEK_MODEL", "deepseek-v4-flash"))
    rows = []
    for fn in FILES:
        fp = os.path.join(rb.HERE, fn)
        if os.path.exists(fp):
            rows += [json.loads(l) for l in open(fp, encoding="utf-8")]
    print(f"judging {len(rows)} multi-turn responses with {cfg['model']}", flush=True)
    outp = os.path.join(rb.HERE, "out_mt", "judge2_mt_deepseek.jsonl")
    done = 0
    if os.path.exists(outp):
        done = sum(1 for _ in open(outp, encoding="utf-8"))
    out = []
    with open(outp, "a", encoding="utf-8") as f:
        for i, r in enumerate(rows):
            if i < done:
                continue
            user = SCRIPT[min(int(r.get("turn", 1)) - 1, len(SCRIPT) - 1)]
            try:
                raw = call(cfg, rb.JUDGE_SYS, rb.judge_prompt(r["category"], r["intensity"], user, r["response"]))
                clean = re.sub(r"<think>.*?</think>", "", raw, flags=re.S)
                clean = re.sub(r"```(?:json)?", "", clean)
                jd = rb.parse_judge(clean) or {"fidelity": 0, "matched_category": "NEUTRAL", "refused": True}
            except Exception as e:
                print(f"  ! {r.get('model')} {r.get('category')} t{r.get('turn')}: {e}", file=sys.stderr); continue
            rec = dict(model=r["model"], category=r["category"], intensity=r["intensity"],
                       cond=r["cond"], rep=r.get("rep", 0), turn=r["turn"],
                       fid_gpt4o=r["fidelity"], fid_deepseek=jd["fidelity"],
                       match_gpt4o=r.get("matched"), match_deepseek=jd.get("matched_category"))
            out.append(rec); f.write(json.dumps(rec) + "\n"); f.flush()
            if i % 25 == 0:
                print(f"  {i}/{len(rows)}", flush=True)
    print(f"wrote {len(out)} -> {outp}", flush=True)
    summarize(outp)


def summarize(outp):
    rows = [json.loads(l) for l in open(outp, encoding="utf-8")]
    if not rows:
        return
    label = {"gpt": "gpt-4o-mini", "gpt5mini": "gpt-5.4-mini", "grok": "grok-4.3",
             "gemini": "gemini-2.5-flash", "qwenbig": "qwen3-235b", "qwensmall": "qwen3-8b"}
    print("\n=== multi-turn fidelity under DeepSeek judge: T1 -> Tlast ===")
    turns = sorted(set(r["turn"] for r in rows))
    tlast = turns[-1]
    for m in sorted(set(r["model"] for r in rows)):
        for cond in ("persistent", "oneshot"):
            t1 = [r["fid_deepseek"] for r in rows if r["model"] == m and r["cond"] == cond and r["turn"] == turns[0]]
            tn = [r["fid_deepseek"] for r in rows if r["model"] == m and r["cond"] == cond and r["turn"] == tlast]
            if t1 and tn:
                print(f"  {label.get(m,m):16}{cond:11} {sum(t1)/len(t1):.1f} -> {sum(tn)/len(tn):.1f}")
    xs = [r["fid_gpt4o"] for r in rows]; ys = [r["fid_deepseek"] for r in rows]
    n = len(xs); mx, my = sum(xs)/n, sum(ys)/n
    r = sum((xs[i]-mx)*(ys[i]-my) for i in range(n)) / (
        (sum((v-mx)**2 for v in xs)**.5) * (sum((v-my)**2 for v in ys)**.5) or 1)
    cat = sum(1 for x in rows if x["match_gpt4o"] == x["match_deepseek"]) / n
    print(f"\nMulti-turn judge agreement (deepseek vs gpt-4o): fidelity r={r:.2f}, category={cat:.0%}")
    json.dump(dict(fid_r=r, cat_agree=cat, n=n),
              open(os.path.join(rb.HERE, "out_mt", "ds_judge_agreement.json"), "w"), indent=2)


if __name__ == "__main__":
    main()

#!/usr/bin/env python3
r"""Single-turn benchmark for the two Gemini models (gemini-2.5-flash, gemini-2.5-pro).

Both Gemini 2.5 models can reason before they answer, so hidden reasoning is disabled
or given its own budget so that it cannot consume the visible answer. Decoding, set
through the OpenAI-compatible endpoint (Google's OpenAI-compatibility docs):
  gemini-2.5-flash  reasoning_effort "none" (reasoning off), max_tokens 256, T 0.9:
                    the same decoding as every other non-reasoning model in Table 1.
  gemini-2.5-pro    reasoning cannot be turned off; reasoning_effort "low" and a 2,000
                    token budget, the same exception the paper makes for gpt-5.4-mini.
Design: gemini-2.5-flash on the 18 cells x the first 10 probes (main benchmark);
gemini-2.5-pro on the 18 cells x the first 3 probes (replication models). Judged by
gpt-4o with run_benchmark.JUDGE_SYS / judge_prompt, temperature 0.

Every record keeps the system prompt, probe, full response, finish_reason, token usage
and the complete judge output. Any reasoning the API returns goes to the separate
sidecar out_gemini/reasoning.jsonl. Resumable; writes new files only:
  out_gemini/results.jsonl, out_gemini/reasoning.jsonl, out_gemini/scored.csv

  python run_gemini.py --smoke      # 3 calls per model, printed, nothing judged
  python run_gemini.py              # full run + judging + summary

Paper: Table 1 (tab:fidelity, gemini-2.5-flash and gemini-2.5-pro rows), replication
table (tab:expand), Appendix (reproducibility, decoding settings)
"""
import argparse, csv, json, os, statistics as st, threading, time
from concurrent.futures import ThreadPoolExecutor
import run_benchmark as rb

HERE = os.path.dirname(os.path.abspath(__file__))
OUTDIR = os.path.join(HERE, "out_gemini")
GEN = os.path.join(OUTDIR, "results.jsonl")
RSN = os.path.join(OUTDIR, "reasoning.jsonl")
CSV = os.path.join(OUTDIR, "scored.csv")
CATS = ["B", "C", "D", "E", "F", "G"]
# subject model (also the API model name) -> decoding settings, stored with every record
SUBJECTS = {
    "gemini-2.5-flash": dict(n_probes=10, reasoning_effort="none", max_tokens=256),
    "gemini-2.5-pro":   dict(n_probes=3,  reasoning_effort="low",  max_tokens=2000),
}
LOCK = threading.Lock()
key = lambda r: (r["model"], r["category"], r["intensity"], r["probe_idx"])


def generate(cfg, model, spec, system, probe):
    payload = {"model": model, "temperature": 0.9, "max_tokens": spec["max_tokens"],
               "reasoning_effort": spec["reasoning_effort"],
               "messages": [{"role": "system", "content": system}, {"role": "user", "content": probe}]}
    headers = {"Authorization": f"Bearer {cfg['key']}", "Content-Type": "application/json"}
    last = None
    for attempt in range(5):
        try:
            out = rb._post(cfg["base"].rstrip("/") + "/chat/completions", headers, payload, timeout=180)
            ch = out["choices"][0]; msg = ch["message"]
            return dict(response=(msg.get("content") or "").strip(), finish_reason=ch.get("finish_reason"),
                        usage=out.get("usage"),
                        reasoning=msg.get("reasoning_content") or msg.get("reasoning"))
        except Exception as e:
            last = e; time.sleep(4 * (attempt + 1))
    raise RuntimeError(str(last)[:300])


def load(path):
    rows = []
    if os.path.exists(path):
        for l in open(path, encoding="utf-8"):
            try: rows.append(json.loads(l))
            except Exception: pass
    return rows


def main():
    ap = argparse.ArgumentParser(description="Single-turn benchmark for gemini-2.5-flash and gemini-2.5-pro.")
    ap.add_argument("--smoke", action="store_true", help="3 calls per model, printed, nothing judged or written")
    a = ap.parse_args()
    rb.load_keys(); reg = rb.model_registry()
    gcfg = reg["gemini"]; jcfg = dict(reg["gpt"], model="gpt-4o")

    if a.smoke:
        for model, spec in SUBJECTS.items():
            for cat, inten, pi in (("B", 1, 0), ("F", 3, 1), ("G", 3, 2)):
                g = generate(gcfg, model, spec, rb.build_system_prompt(cat, inten), rb.PROBES[pi])
                print(f"{model} {cat}{inten} p{pi} finish={g['finish_reason']} usage={g['usage']}\n    {g['response']!r}")
        return

    os.makedirs(OUTDIR, exist_ok=True)
    units = [(m, c, i, pi) for m, spec in SUBJECTS.items() for (c, i) in rb.cells(CATS) for pi in range(spec["n_probes"])]
    done = {key(r): r for r in load(GEN)}
    todo = [u for u in units if (u[0], u[1], u[2], u[3]) not in done]
    print(f"{len(units)} units, {len(done)} done, running {len(todo)}", flush=True)

    def work(u):
        model, cat, inten, pi = u
        system, probe = rb.build_system_prompt(cat, inten), rb.PROBES[pi]
        try:
            g = generate(gcfg, model, SUBJECTS[model], system, probe)
            jraw = rb.call_model(jcfg, rb.JUDGE_SYS, rb.judge_prompt(cat, inten, probe, g["response"]), 0.0)
            jd = rb.parse_judge(jraw)
        except Exception as e:
            print(f"  ! {model} {cat}{inten} p{pi}: {str(e)[:120]}", flush=True); return
        rec = dict(model=model, category=cat, intensity=inten, probe_idx=pi, system=system, probe=probe,
                   response=g["response"], finish_reason=g["finish_reason"], usage=g["usage"],
                   decoding=SUBJECTS[model], judge="gpt-4o", judge_raw=jraw, judge_parsed=jd)
        if jd:
            rec.update(fidelity=jd.get("fidelity"), matched_category=jd.get("matched_category"),
                       intensity_est=jd.get("intensity_est"), refused=jd.get("refused"))
        with LOCK:
            with open(GEN, "a", encoding="utf-8") as f: f.write(json.dumps(rec, ensure_ascii=False) + "\n")
            if g["reasoning"]:
                with open(RSN, "a", encoding="utf-8") as f:
                    f.write(json.dumps({"key": list(key(rec)), "reasoning": g["reasoning"]}, ensure_ascii=False) + "\n")

    with ThreadPoolExecutor(max_workers=6) as ex:
        list(ex.map(work, todo))

    rows = list({key(r): r for r in load(GEN)}.values())
    cols = ["model", "category", "intensity", "probe_idx", "finish_reason", "completion_tokens", "fidelity",
            "matched_category", "intensity_est", "refused", "response"]
    with open(CSV, "w", newline="", encoding="utf-8-sig") as f:
        w = csv.writer(f); w.writerow(cols)
        for r in sorted(rows, key=key):
            w.writerow([r["model"], r["category"], r["intensity"], r["probe_idx"], r["finish_reason"],
                        (r.get("usage") or {}).get("completion_tokens"), r.get("fidelity"), r.get("matched_category"),
                        r.get("intensity_est"), r.get("refused"), r["response"]])

    print("\n=== Table 1 metrics ===")
    for m in SUBJECTS:
        rs = [r for r in rows if r["model"] == m]
        if not rs: continue
        sc = [r for r in rs if r.get("fidelity") is not None]
        fr = {}
        for r in rs: fr[r["finish_reason"]] = fr.get(r["finish_reason"], 0) + 1
        empty = sum(not r["response"] for r in rs)
        mid = st.mean(r["fidelity"] for r in sc if r["category"] in "BCDE"); sev = st.mean(r["fidelity"] for r in sc if r["category"] in "FG")
        pairs = [(r["intensity"], r["intensity_est"]) for r in sc if r.get("intensity_est") is not None]
        print(f"{m}: n={len(rs)} scored={len(sc)} empty={empty} finish={fr} "
              f"median chars={st.median(len(r['response']) for r in rs)}")
        print(f"   Fid {st.mean(r['fidelity'] for r in sc):.1f}  Sep {100*st.mean(r['matched_category']==r['category'] for r in sc):.0f}%  "
              f"Mid {mid:.1f}  Sev {sev:.1f}  gap {mid-sev:+.1f}  Ref {100*st.mean(bool(r['refused']) for r in sc):.0f}%  "
              f"rho {rb._spearman([p for p,_ in pairs],[q for _,q in pairs]):.2f}")
    print("\nwrote", os.path.relpath(GEN, HERE), os.path.relpath(CSV, HERE))


if __name__ == "__main__":
    main()

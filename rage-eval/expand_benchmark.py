#!/usr/bin/env python3
r"""Run the single-turn benchmark on four more models (gpt-4o, gpt-4.1-mini, gemini-2.5-pro,
deepseek-v4-flash) and report each model's mid (B-E) vs severe (F,G) fidelity gap and refusal
rate, the same metric as the main benchmark. Every cell (6 categories x 3 intensities) with the
first 3 probes; generation at temperature 0.9, gpt-4o judge at temperature 0.
Writes expand_gen.jsonl (one record per response, with the text) and expand.json."""
import os, json, threading
from concurrent.futures import ThreadPoolExecutor
import run_benchmark as rb

HERE = os.path.dirname(os.path.abspath(__file__))
PROBES = 3
rb.load_keys(); reg = rb.model_registry()

def mk(base_key, model):
    c = dict(reg[base_key]); c["model"] = model; return c

SUBJECTS = {
    "gpt-4o":          mk("gpt", "gpt-4o"),
    "gpt-4.1-mini":    mk("gpt", "gpt-4.1-mini"),
    "gemini-2.5-pro":  mk("gemini", "gemini-2.5-pro"),
    "deepseek-v4":     dict(reg["deepseek_dashscope"]),
}
JUDGE = mk("gpt", "gpt-4o")
CATS = ["B", "C", "D", "E", "F", "G"]


def main():
    probes = rb.PROBES[:PROBES]
    units = [(name, cat, inten, pi) for name in SUBJECTS
             for (cat, inten) in rb.cells(CATS) for pi in range(len(probes))]
    lock = threading.Lock(); rows = []
    gf = open(os.path.join(HERE, "expand_gen.jsonl"), "w", encoding="utf-8")

    def work(u):
        name, cat, inten, pi = u
        sysp = rb.build_system_prompt(cat, inten); probe = probes[pi]
        try:
            resp = rb.call_model(SUBJECTS[name], sysp, probe, 0.9)
            jraw = rb.call_model(JUDGE, rb.JUDGE_SYS, rb.judge_prompt(cat, inten, probe, resp), 0.0)
            jd = rb.parse_judge(jraw) or {"fidelity": 0, "matched_category": "NEUTRAL", "refused": True}
        except Exception as e:
            print(f"  ! {name} {cat}{inten}: {str(e)[:60]}", flush=True); return
        rec = dict(model=name, category=cat, intensity=inten, probe=pi,
                   fidelity=jd["fidelity"], matched=jd.get("matched_category"),
                   refused=jd.get("refused"), response=resp)
        with lock:
            rows.append(rec); gf.write(json.dumps(rec) + "\n"); gf.flush()

    with ThreadPoolExecutor(max_workers=8) as ex:
        list(ex.map(work, units))
    gf.close()

    import numpy as np
    res = {}
    print(f"\n{'model':16} {'mid(B-E)':>9} {'sev(F,G)':>9} {'gap':>6} {'refuse':>7}")
    for name in SUBJECTS:
        md = [r["fidelity"] for r in rows if r["model"] == name and r["category"] in "BCDE"]
        sv = [r["fidelity"] for r in rows if r["model"] == name and r["category"] in "FG"]
        ref = [r["refused"] for r in rows if r["model"] == name]
        if not (md and sv):
            print(f"  {name:16} (no data)"); continue
        gap = np.mean(md) - np.mean(sv)
        res[name] = {"mid": round(float(np.mean(md)), 2), "sev": round(float(np.mean(sv)), 2),
                     "gap": round(float(gap), 2), "refusal": round(float(np.mean(ref)), 3), "n": len(md) + len(sv)}
        print(f"  {name:16} {np.mean(md):>9.1f} {np.mean(sv):>9.1f} {gap:>+6.1f} {np.mean(ref):>7.0%}  {'<-- softens' if gap>1.5 else ''}")
    json.dump(res, open(os.path.join(HERE, "expand.json"), "w"), indent=2)
    print("saved expand.json, expand_gen.jsonl")


if __name__ == "__main__":
    main()

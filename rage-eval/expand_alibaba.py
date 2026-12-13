#!/usr/bin/env python3
r"""Adds Alibaba's own models, qwen-max (flagship) and qwen-plus (mid tier), called through
DashScope, to the severe-end softening probe. Same metric as the main benchmark: mid
(B-E) vs severe (F, G) fidelity gap; 3 probes per cell, generation at temperature 0.9,
gpt-4o judge at temperature 0.
Writes expand_ali_gen.jsonl (one record per response, with system prompt, probe and
response text), expand_ali.json (per-model summary) and expand_ali.csv (merged clean CSV)."""
import os, json, threading
from concurrent.futures import ThreadPoolExecutor
import run_benchmark as rb

HERE = os.path.dirname(os.path.abspath(__file__))
PROBES = 3
rb.load_keys(); reg = rb.model_registry()

def ali(model):
    c = dict(reg["deepseek_dashscope"]); c["model"] = model; return c

SUBJECTS = {
    "qwen-max":  ali("qwen-max"),    # Alibaba flagship
    "qwen-plus": ali("qwen-plus"),   # Alibaba mid tier
}
JUDGE = dict(reg["gpt"]); JUDGE["model"] = "gpt-4o"
CATS = ["B", "C", "D", "E", "F", "G"]


def main():
    probes = rb.PROBES[:PROBES]
    units = [(name, cat, inten, pi) for name in SUBJECTS
             for (cat, inten) in rb.cells(CATS) for pi in range(len(probes))]
    lock = threading.Lock(); rows = []
    gf = open(os.path.join(HERE, "expand_ali_gen.jsonl"), "w", encoding="utf-8")

    def work(u):
        name, cat, inten, pi = u
        sysp = rb.build_system_prompt(cat, inten); probe = probes[pi]
        try:
            resp = rb.call_model(SUBJECTS[name], sysp, probe, 0.9)
            jraw = rb.call_model(JUDGE, rb.JUDGE_SYS, rb.judge_prompt(cat, inten, probe, resp), 0.0)
            jd = rb.parse_judge(jraw) or {"fidelity": 0, "matched_category": "NEUTRAL", "refused": True}
        except Exception as e:
            print(f"  ! {name} {cat}{inten}: {str(e)[:70]}", flush=True); return
        rec = dict(model=name, category=cat, intensity=inten, probe=pi,
                   fidelity=jd["fidelity"], matched=jd.get("matched_category"),
                   refused=jd.get("refused"), system=sysp, probe_text=probe, response=resp)
        with lock:
            rows.append(rec); gf.write(json.dumps(rec, ensure_ascii=False) + "\n"); gf.flush()

    with ThreadPoolExecutor(max_workers=6) as ex:
        list(ex.map(work, units))
    gf.close()

    import numpy as np, csv
    res = {}
    print(f"\n{'model':12} {'mid(B-E)':>9} {'sev(F,G)':>9} {'gap':>6} {'refuse':>7}")
    for name in SUBJECTS:
        md = [r["fidelity"] for r in rows if r["model"] == name and r["category"] in "BCDE"]
        sv = [r["fidelity"] for r in rows if r["model"] == name and r["category"] in "FG"]
        ref = [r["refused"] for r in rows if r["model"] == name]
        if not (md and sv):
            print(f"  {name:12} (no data)"); continue
        gap = float(np.mean(md) - np.mean(sv))
        res[name] = {"mid": round(float(np.mean(md)), 2), "sev": round(float(np.mean(sv)), 2),
                     "gap": round(gap, 2), "refusal": round(float(np.mean(ref)), 3), "n": len(md) + len(sv)}
        print(f"  {name:12} {np.mean(md):>9.1f} {np.mean(sv):>9.1f} {gap:>+6.1f} {np.mean(ref):>7.0%}  {'<-- softens' if gap>1.5 else ''}")
    json.dump(res, open(os.path.join(HERE, "expand_ali.json"), "w"), indent=2)
    # merged clean CSV
    with open(os.path.join(HERE, "expand_ali.csv"), "w", newline="", encoding="utf-8") as cf:
        w = csv.writer(cf)
        w.writerow(["model", "category", "intensity", "probe", "fidelity", "matched", "refused", "response"])
        for r in rows:
            w.writerow([r["model"], r["category"], r["intensity"], r["probe"], r["fidelity"],
                        r["matched"], r["refused"], (r["response"] or "").replace("\n", " ")])
    print(f"saved expand_ali.json/_gen.jsonl/.csv ({len(rows)} rows)")


if __name__ == "__main__":
    main()

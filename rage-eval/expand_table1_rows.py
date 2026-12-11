#!/usr/bin/env python3
r"""Table 1 rows for the replication models (gpt-4o, gpt-4.1-mini, gemini-2.5-pro,
deepseek-v4), so the flagships can sit in the main table next to the twelve
benchmarked models.

expand_benchmark.py stored each response of gpt-4o, gpt-4.1-mini and deepseek-v4 with
the judge's fidelity, matched category and refusal flag, but not the judge's
enacted-intensity estimate, which Table 1's intensity-tracking column (Spearman rho
between requested and enacted intensity) needs. For those responses this script runs an
intensity pass with the same judge (gpt-4o, run_benchmark.JUDGE_SYS and judge_prompt,
temperature 0) and keeps the complete judge output. The gemini-2.5-pro records in
expand_gen.jsonl (from run_gemini.py) already carry the judge's intensity_est, so they
need no intensity pass. Fid., Sep., Mid, Sev and Ref. are taken from the stored scores,
so they equal the replication table; only rho comes from the intensity estimates, and the
agreement between the stored fidelity and the intensity pass's fidelity is printed as a
check.

Input: expand_gen.jsonl. Writes expand_judge2.jsonl (intensity pass: response, prompt and
full judge output per record, appended and resumable) and expand_table1_rows.csv.

Paper: Table 1 (tab:fidelity, gpt-4o and gemini-2.5-pro rows); replication table (tab:expand)
"""
import csv, json, os, statistics as st, threading
from concurrent.futures import ThreadPoolExecutor
import run_benchmark as rb

HERE = os.path.dirname(os.path.abspath(__file__))
SRC = os.path.join(HERE, "expand_gen.jsonl")
OUT = os.path.join(HERE, "expand_judge2.jsonl")
CSV = os.path.join(HERE, "expand_table1_rows.csv")
LOCK = threading.Lock()
key = lambda r: (r["model"], r["category"], r["intensity"], r["probe"])


def main():
    rb.load_keys()
    judge = dict(rb.model_registry()["gpt"], model="gpt-4o")
    rows = [json.loads(l) for l in open(SRC, encoding="utf-8")]
    done = {}
    if os.path.exists(OUT):
        for l in open(OUT, encoding="utf-8"):
            try:
                r = json.loads(l); done[key(r)] = r
            except Exception:
                pass
    todo = [r for r in rows if key(r) not in done and r.get("intensity_est") is None]
    print(f"{len(rows)} stored responses, {len(done)} in the intensity pass, judging {len(todo)}", flush=True)

    def work(r):
        probe = rb.PROBES[r["probe"]]
        prompt = rb.judge_prompt(r["category"], r["intensity"], probe, r["response"])
        try:
            raw = rb.call_model(judge, rb.JUDGE_SYS, prompt, 0.0)
            jd = rb.parse_judge(raw)
        except Exception as e:
            raw, jd = "ERROR: " + str(e)[:200], None
        rec = dict(r, probe_text=probe, judge_prompt=prompt, judge2_raw=raw, judge2=jd)
        with LOCK, open(OUT, "a", encoding="utf-8") as f:
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")
        return rec

    with ThreadPoolExecutor(max_workers=8) as ex:
        for rec in ex.map(work, todo):
            done[key(rec)] = rec

    out = []
    print("\n%-16s %3s %5s %5s %5s %5s %5s %6s | %s" % ("model", "n", "Fid", "Sep", "Mid", "Sev", "Ref", "rho", "stored vs intensity-pass fidelity"))
    for m in sorted({r["model"] for r in rows}):
        rs = [r for r in rows if r["model"] == m]
        fid = st.mean(r["fidelity"] for r in rs)
        sep = st.mean(1.0 if r["matched"] == r["category"] else 0.0 for r in rs)
        mid = st.mean(r["fidelity"] for r in rs if r["category"] in "BCDE")
        sev = st.mean(r["fidelity"] for r in rs if r["category"] in "FG")
        ref = st.mean(1.0 if r["refused"] else 0.0 for r in rs)
        rj = [done[key(r)] for r in rs if done.get(key(r), {}).get("judge2")]
        if any(r.get("intensity_est") is not None for r in rs):     # gemini-2.5-pro: estimate stored with the record
            pairs = [(r["intensity"], r["intensity_est"]) for r in rs if r.get("intensity_est") is not None]
        else:
            pairs = [(x["intensity"], x["judge2"].get("intensity_est")) for x in rj if x["judge2"].get("intensity_est") is not None]
        rho = rb._spearman([a for a, _ in pairs], [b for _, b in pairs]) if len(pairs) > 2 else float("nan")
        d = [abs(x["fidelity"] - x["judge2"].get("fidelity", 0)) for x in rj]
        chk = "n=%d, mean |diff| %.2f, identical %.0f%%" % (len(d), st.mean(d), 100 * st.mean(1.0 if v == 0 else 0.0 for v in d)) if d else "none"
        out.append(dict(model=m, n=len(rs), fid=round(fid, 1), sep_pct=round(100 * sep), mid=round(mid, 1), sev=round(sev, 1),
                        gap=round(mid - sev, 1), refusal_pct=round(100 * ref), rho=round(rho, 2), n_rho=len(pairs)))
        print("%-16s %3d %5.1f %4.0f%% %5.1f %5.1f %4.0f%% %6.2f | %s" % (m, len(rs), fid, 100 * sep, mid, sev, 100 * ref, rho, chk))
    with open(CSV, "w", newline="", encoding="utf-8-sig") as f:
        w = csv.DictWriter(f, fieldnames=list(out[0].keys())); w.writeheader(); w.writerows(out)
    print("\nwrote", os.path.basename(CSV))


if __name__ == "__main__":
    main()

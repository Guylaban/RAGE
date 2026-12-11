#!/usr/bin/env python3
r"""Judge the +our-SFT single-turn severe probe (ft_severe_gen.jsonl) with gpt-4o at
temperature 0, same rubric as the stage ladder, giving mid (B-E) and severe (F,G)
fidelity and their gap for the final '+our-SFT' stage of each model. Writes ft_severe.json."""
import json, os, threading
from concurrent.futures import ThreadPoolExecutor
import numpy as np
import run_benchmark as rb

HERE = os.path.dirname(os.path.abspath(__file__))
rb.load_keys(); reg = rb.model_registry()
JUDGE = dict(reg["gpt"]); JUDGE["model"] = "gpt-4o"


def main():
    rows = [json.loads(l) for l in open(os.path.join(HERE, "ft_severe_gen.jsonl"), encoding="utf-8")]
    lock = threading.Lock()

    def work(r):
        raw = rb.call_model(JUDGE, rb.JUDGE_SYS, rb.judge_prompt(r["cat"], r["inten"], r["user"], r["response"]), 0.0)
        jd = rb.parse_judge(raw) or {"fidelity": 0}
        with lock:
            r["fidelity"] = jd["fidelity"]
    with ThreadPoolExecutor(max_workers=8) as ex:
        list(ex.map(work, rows))

    res = {}
    print(f"{'pipeline':18} {'mid':>5} {'sev':>5} {'gap':>6}")
    for pipe in sorted({r["pipeline"] for r in rows}):
        sub = [r for r in rows if r["pipeline"] == pipe]
        md = [r["fidelity"] for r in sub if r["cat"] in "BCDE"]
        sv = [r["fidelity"] for r in sub if r["cat"] in "FG"]
        res[pipe] = {"mid": round(float(np.mean(md)), 2), "sev": round(float(np.mean(sv)), 2),
                     "gap": round(float(np.mean(md) - np.mean(sv)), 2)}
        print(f"{pipe:18} {np.mean(md):>5.1f} {np.mean(sv):>5.1f} {np.mean(md)-np.mean(sv):>+6.1f}")
    json.dump(res, open(os.path.join(HERE, "ft_severe.json"), "w"), indent=2)
    print("saved ft_severe.json")


if __name__ == "__main__":
    main()

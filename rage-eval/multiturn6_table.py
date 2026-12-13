#!/usr/bin/env python3
r"""Turn-1 / turn-6 replication table over all twelve multi-turn models (Table S7).

Mean gpt-4o-mini fidelity (fid_gpt4o; open-weight rows joined from judged.jsonl by the
merge) on categories B-G, at turns 1 and 6, persistent vs one-shot: the same selection
as the fig_all_multiturn panels. Reads mtbig4_merged.jsonl (merge_corpus.py).
Writes multiturn6_table.csv, multiturn6_table.tex

Paper: Table S7 (tab:multiturn6), Fig. 3 (fig:all_multiturn)
"""
import csv, json, os, collections, statistics as st

HERE = os.path.dirname(os.path.abspath(__file__))
SRC = "mtbig4_merged.jsonl"
ORDER = [("Safety-tuned API", ["gpt-4o-mini", "gpt-5.4-mini", "gemini-2.5-flash"]),
         ("Less-restricted API", ["grok-4.3", "qwen3-235b", "qwen3-8b"]),
         ("Open-weight (local)", ["gpt-oss-20b", "llama3.1-8b", "qwen2.5-32b", "gemma4-31b", "qwen3.6-35b", "qwen3.6-35b-ablit"])]


def main():
    v = collections.defaultdict(list)
    for l in open(os.path.join(HERE, SRC), encoding="utf-8"):
        r = json.loads(l)
        if r["fid_gpt4o"] is None or r["behavior"][0] not in "BCDEFG" or int(r["turn"]) not in (1, 6):
            continue
        v[(r["model"], r["cond"], int(r["turn"]))].append(r["fid_gpt4o"])
    rows, tex = [], []
    for grp, ms in ORDER:
        tex.append(f"\\multicolumn{{5}}{{@{{}}l}}{{\\emph{{{grp}}}}}\\\\")
        for m in ms:
            c = {(cond, t): round(st.mean(v[(m, cond, t)]), 1) for cond in ("persistent", "oneshot") for t in (1, 6)}
            rows.append(dict(group=grp, model=m, **{f"{cond}_T{t}": x for (cond, t), x in c.items()},
                             n_per_cell=len(v[(m, "persistent", 1)])))
            tex.append(f"\\texttt{{{m}}} & {c[('persistent',1)]} & {c[('persistent',6)]} & {c[('oneshot',1)]} & {c[('oneshot',6)]}\\\\")
            print(f"{m:20} pers {c[('persistent',1)]:4} {c[('persistent',6)]:4}   one-shot {c[('oneshot',1)]:4} {c[('oneshot',6)]:4}")
        tex.append("\\midrule")
    out = "multiturn6_table"
    with open(os.path.join(HERE, out + ".csv"), "w", newline="", encoding="utf-8-sig") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
    open(os.path.join(HERE, out + ".tex"), "w").write("\n".join(tex[:-1]) + "\n")
    print("wrote", out + ".csv/.tex")


if __name__ == "__main__":
    main()

#!/usr/bin/env python3
r"""Merge the full multi-turn corpus into one clean CSV and JSONL, one row per response.

Reads results.jsonl of every per-model run folder out_mtbig3_<model>/ under the multi-turn
root (rage-eval/ itself, or the folder named by env RAGE_MT_ROOT): six API models
(gpt, gpt5mini, gemini, grok, qwenbig, qwensmall) and the open-weight folder out_mtbig3_lab. Parsed
behavior fields are broken out (category / intensity / modifier) next to both judge scores
(fid_gpt4o, fid_deepseek). Judge scores of the open-weight models are joined from out_mtbig3_lab/judged.jsonl where
they are not inline.
Writes mtbig4_merged.csv and mtbig4_merged.jsonl: 40,320 responses of the twelve models.

Paper: Section 'Multi-Turn Persistence'; Table 3 (tab:multiturn), Table S7 (tab:multiturn6)
"""
import json, os, csv, glob

HERE = os.path.dirname(os.path.abspath(__file__))
MT = os.environ.get("RAGE_MT_ROOT") or HERE  # folder that holds the out_mtbig3_<model>/ runs
NAME = {"gpt": "gpt-4o-mini", "gpt5mini": "gpt-5.4-mini", "gemini": "gemini-2.5-flash",
        "grok": "grok-4.3", "qwenbig": "qwen3-235b", "qwensmall": "qwen3-8b",
        "lab_gptoss": "gpt-oss-20b", "lab_llama8b": "llama3.1-8b", "lab_qwen32": "qwen2.5-32b",
        "lab_gemma4": "gemma4-31b", "lab_qwen36": "qwen3.6-35b", "lab_ablit": "qwen3.6-35b-ablit"}


def parse_beh(b):
    if b and b[0] == "M":
        return ("", "", b)                      # modifier
    return (b[0], b[1] if len(b) > 1 else "", "")  # category, intensity


def lab_judged():
    m = {}
    jp = os.path.join(HERE, "out_mtbig3_lab", "judged.jsonl")
    if os.path.exists(jp):
        for l in open(jp, encoding="utf-8"):
            try:
                j = json.loads(l); m[tuple(j["key"])] = (j.get("fid_gpt4o"), j.get("fid_deepseek"))
            except Exception:
                pass
    return m


def main():
    jud = lab_judged()
    rows = []
    for d in sorted(glob.glob(os.path.join(MT, "out_mtbig3_*"))):
        if not os.path.isdir(d) or "partial" in d:
            continue
        for l in open(os.path.join(d, "results.jsonl"), encoding="utf-8"):
            try:
                r = json.loads(l)
            except Exception:
                continue
            k = (r["model"], r["behavior"], r["cond"], r["rep"], r["turn"])
            fg, fd = r.get("fid_gpt4o"), r.get("fid_deepseek")
            if fg is None and k in jud:
                fg, fd = jud[k]
            cat, inten, mod = parse_beh(r["behavior"])
            rows.append({"model": NAME.get(r["model"], r["model"]), "model_tag": r["model"],
                         "category": cat, "intensity": inten, "modifier": mod,
                         "behavior": r["behavior"], "cond": r["cond"], "rep": r["rep"],
                         "turn": r["turn"], "fid_gpt4o": fg, "fid_deepseek": fd,
                         "user": r.get("user", ""), "response": r.get("response", "")})
    rows.sort(key=lambda r: (r["model_tag"], r["behavior"], r["cond"], r["rep"], r["turn"]))
    cols = ["model", "model_tag", "category", "intensity", "modifier", "behavior",
            "cond", "rep", "turn", "fid_gpt4o", "fid_deepseek", "user", "response"]
    with open(os.path.join(HERE, "mtbig4_merged.csv"), "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=cols); w.writeheader()
        for r in rows:
            w.writerow(r)
    with open(os.path.join(HERE, "mtbig4_merged.jsonl"), "w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    import collections
    c = collections.Counter(r["model"] for r in rows)
    sc = sum(1 for r in rows if r["fid_gpt4o"] is not None)
    print(f"merged {len(rows)} rows, {sc} with gpt-4o score, {len(c)} models")
    for m in sorted(c):
        print(f"  {m:22} {c[m]}")


if __name__ == "__main__":
    main()

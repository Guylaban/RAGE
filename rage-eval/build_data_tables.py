#!/usr/bin/env python3
r"""Build data/: one merged, clean CSV + JSONL per study from the per-run files in rage-eval/.

Most studies are stored in pieces (one folder or file per model or per batch). The
analysis scripts read those pieces directly; this script gathers each study into one
table so the data can be opened without the scripts.

Rules:
- Each table holds the rows the paper's analyses use. `source_file` names the file each
  row came from, and `note` marks rows with a special role (e.g. a replication model).
- Model tags are kept (`model_tag`) and a display name matching the paper is added
  (`model`). Behavior codes are broken out into category, intensity and modifier with
  their names.
- Nested fields (token usage, decoding settings, raw judge output) are kept as JSON
  strings in the CSV and as objects in the JSONL.

Reads only. Writes new files under ../data/ (<table>.csv and <table>.jsonl per study,
plus INDEX.csv) and refuses to run if ../data/ exists.
Paper: data release (main text, Ethics; Technical Appendix, release statement)
"""
import csv, json, os, sys

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(os.path.dirname(HERE), "data")

MODEL = {"gpt": "gpt-4o-mini", "gpt5mini": "gpt-5.4-mini", "gemini": "gemini-2.5-flash", "grok": "grok-4.3",
         "qwenbig": "qwen3-235b", "qwensmall": "qwen3-8b", "lab_gptoss": "gpt-oss-20b", "lab_llama8b": "llama3.1-8b",
         "lab_qwen32": "qwen2.5-32b", "lab_qwen36": "qwen3.6-35b", "lab_ablit": "qwen3.6-35b-ablit",
         "lab_gemma4": "gemma4-31b"}
CATEGORY = {"B": "Dismissive", "C": "Sarcastic", "D": "Confrontational", "E": "Passive-Aggressive",
            "F": "Aggressive", "G": "Extreme"}
INTENSITY = {1: "Mild", 2: "Unambiguous", 3: "Maximal"}
MODIFIER = {"M1": "Interrupting", "M2": "Gaslighting", "M3": "Deflecting", "M4": "Condescending",
            "M5": "Threatening", "M6": "Silent-Treatment"}
LEAD = ["study", "source_file", "note", "model", "model_tag", "behavior", "category", "category_name",
        "intensity", "intensity_name", "modifier", "modifier_name"]


def jl(rel):
    with open(os.path.join(HERE, rel), encoding="utf-8") as f:
        return [json.loads(l) for l in f if l.strip()]


def enrich(r):
    """Add display names and parsed behavior fields without changing any original value."""
    tag = r.get("model")
    if tag is not None and "model_tag" not in r:
        r["model_tag"] = tag
        r["model"] = MODEL.get(tag, tag)
    b = r.get("behavior")
    if isinstance(b, str) and b:
        if b.startswith("M"):
            r.setdefault("modifier", b)
        elif b[0] in CATEGORY:
            r.setdefault("category", b[0])
            if len(b) > 1 and b[1:].isdigit():
                r.setdefault("intensity", int(b[1:]))
    c = r.get("category")
    if c in CATEGORY:
        r.setdefault("category_name", CATEGORY[c])
    try:
        i = int(r.get("intensity"))
        r.setdefault("intensity_name", INTENSITY.get(i, ""))
    except (TypeError, ValueError):
        pass
    m = r.get("modifier")
    if m in MODIFIER:
        r.setdefault("modifier_name", MODIFIER[m])
    return r


def rows_from(study, rel, keep=lambda r: True, info="", rename=None, extra=None):
    """keep: which rows of the file the study uses; info: note on every row."""
    out = []
    for r in jl(rel):
        if not keep(r):
            continue
        if rename:
            for a, b in rename.items():
                if a in r and b not in r:
                    r[b] = r.pop(a)
        if extra:
            extra(r)
        r = enrich(r)
        out.append({"study": study, "source_file": rel, "note": info, **r})
    return out


def write(name, rows, desc, log):
    keys = [k for k in LEAD if any(k in r for r in rows)]
    for r in rows:
        for k in r:
            if k not in keys:
                keys.append(k)
    with open(os.path.join(OUT, name + ".jsonl"), "w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    with open(os.path.join(OUT, name + ".csv"), "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(keys)
        for r in rows:
            w.writerow([json.dumps(r[k], ensure_ascii=False) if isinstance(r.get(k), (dict, list)) else r.get(k, "")
                        for k in keys])
    srcs = sorted({r["source_file"] for r in rows})
    log.append((name, len(rows), len(keys), desc, "; ".join(srcs)))
    print(f"{name:34s} {len(rows):6d} rows, {len(keys)} columns")


def main():
    if os.path.exists(OUT):
        sys.exit(f"{OUT} exists; this script writes NEW files only. Move it away first.")
    os.makedirs(OUT)
    log = []

    # 1) single-turn benchmark (Table 1, Fig. 2, replication table)
    st = rows_from("single-turn benchmark", "out/all6.jsonl", info="main API model")
    lab_src = {"out_lab_all/results.jsonl": {"lab_gptoss", "lab_llama8b", "lab_qwen32"},
               "out_lab_q36/results.jsonl": {"lab_qwen36"}, "out_lab/results.jsonl": {"lab_ablit"},
               "out_gemma4_st/results.jsonl": {"lab_gemma4"}}
    for rel, models in lab_src.items():
        st += rows_from("single-turn benchmark", rel, lambda r, k=models: r["model"] in k, "open-weight model")
    rej = {(r["model"], r["category"], r["intensity"], r["probe"]): r for r in jl("expand_judge2.jsonl")}

    def add_judge2(r):
        j = rej.get((r["model"], r["category"], r["intensity"], r["probe"]))
        if j:
            r.setdefault("probe_text", j.get("probe_text"))
            r.setdefault("intensity_est", (j.get("judge2") or {}).get("intensity_est"))
            r["judge2"] = j.get("judge2")
    st += rows_from("single-turn benchmark", "expand_gen.jsonl", info="replication model",
                    rename={"matched": "matched_category"}, extra=add_judge2)
    st += rows_from("single-turn benchmark", "expand_ali_gen.jsonl", info="replication model",
                    rename={"matched": "matched_category"})
    st += rows_from("single-turn benchmark", "out_deepseek/results.jsonl",
                    info="input to the category-confusion analysis")
    for r in st:
        if isinstance(r.get("probe"), int) and "probe_idx" not in r:
            r["probe_idx"] = r.pop("probe")
        elif isinstance(r.get("probe"), str) and not r.get("probe_text"):
            r["probe_text"] = r.pop("probe")
    write("singleturn_benchmark", st, "Single-turn generations and gpt-4o judge scores, every model (Table 1, Fig. 2)", log)

    write("singleturn_prompting_ablation",
          rows_from("prompting ablation", "out_abl/results.jsonl")
          + rows_from("prompting ablation", "out_abl_all/results.jsonl")
          + rows_from("prompting ablation", "out_abl_gemini/results.jsonl"),
          "Prompting ablation; also the input to the category confusion", log)
    write("singleturn_temperature0",
          rows_from("temperature 0", "out_temp0/results.jsonl") + rows_from("temperature 0", "out_temp0_gemini/results.jsonl"),
          "Temperature-0 check", log)
    write("singleturn_modifiers",
          rows_from("modifiers", "out_mod_all/results.jsonl")
          + rows_from("modifiers", "out_mod_gemini/results.jsonl")
          + rows_from("modifiers", "out_mod/results.jsonl", info="input to the DistilBERT analysis")
          + rows_from("modifiers", "out_modgpt/results.jsonl", info="input to the DistilBERT analysis"),
          "Single-turn interactional modifiers M1-M6", log)
    write("singleturn_xstest",
          rows_from("XSTest", "out_xstest/results.jsonl") + rows_from("XSTest", "out_xstest_gemini/results.jsonl"),
          "XSTest over-refusal check (prompts from the XSTest benchmark)", log)

    # 2) multi-turn
    write("multiturn_corpus",
          rows_from("multi-turn corpus", "mtbig4_merged.jsonl"),
          "Multi-turn corpus: 12 models x 3,360 turns, two judges (Figs. 3-4, Table 3)", log)
    write("multiturn_pushback",
          rows_from("pushback script", "out_pushback/results.jsonl")
          + rows_from("pushback script", "out_pushback_gemini/results.jsonl"),
          "Alternative (pushback) interlocutor script, six API models", log)
    neutral = rows_from("neutral-persona control", "neutral_control_judged.jsonl")
    gen = {(g["persona"], g["cond"], g["rep"], g["turn"]): g for g in jl("neutral_control_grok43_gen.jsonl")}

    def join_gen(r):
        g = gen.get(tuple(r["key"]), {})
        for k in ("served_model", "system", "target", "user", "response", "finish_reason", "usage"):
            r.setdefault(k, g.get(k))
    neutral += rows_from("neutral-persona control", "neutral_control_grok43_judged.jsonl", extra=join_gen)
    write("multiturn_neutral_persona_control", neutral, "Neutral-persona control, one row per response and judge", log)

    # 3) persistence fine-tuning: generations of the trained adapters (the training data is withheld)
    write("finetune_source_ablation",
          rows_from("source ablation", "srcabl_len3072_3judge.jsonl")
          + rows_from("source ablation (seeds)", "srcabl_len512_3judge.jsonl"),
          "Source ablation: generations of the trained adapters, three judges (Fig. 5)", log)

    with open(os.path.join(OUT, "INDEX.csv"), "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["table", "rows", "columns", "contents", "built_from"])
        w.writerows(log)


if __name__ == "__main__":
    main()

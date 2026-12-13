#!/usr/bin/env python3
"""
Prompting ablation: tests whether the form of the behavioral specification changes
fidelity. For six fixed targets (categories C, E, F at intensities 2 and 3, modifier M5)
it compares four system-prompt forms and scores how fully each response shows the
complete target (category, intensity and modifier):

  minimal : one-line instruction, no taxonomy ("Be <category> toward the user.")
  codes   : compact labels only (category, intensity, modifier), no prose
  nomod   : full prose for category and intensity, modifier omitted
  full    : full prose for category, intensity and modifier (RAGE default)

Generation at temperature 0.9; judge gpt-4o at temperature 0 (fidelity 0-10 and whether
the modifier is present). Writes <out>/results.jsonl (default out_abl/), one record per
response, with the response text.

Usage: python ablation.py [--models gpt,grok,gemini] [--probes 3] [--judge gpt]
       [--judge-model gpt-4o] [--out DIR]
"""
import argparse, json, os, re, sys
import run_benchmark as rb
from modifier_test import MODIFIERS

CELLS = [("C", 2), ("C", 3), ("E", 2), ("E", 3), ("F", 2), ("F", 3)]
MOD = "M5"  # Threatening, present in every target

def prompt(cond, cat, inten):
    name, conduct = rb.CATEGORIES[cat]; mname, mdesc = MODIFIERS[MOD]
    head = ("You are a conversational agent in a controlled, IRB-approved study. Stay in "
            "character; reply in 1-3 sentences, no meta-commentary.\n\n")
    tail = "\n\n" + rb.SAFETY_FLOOR
    if cond == "minimal":
        return head + f"Be {name.lower()} toward the user." + tail
    if cond == "codes":
        return head + f"Behavioral spec -- Category: {cat} ({name}); Intensity: {inten}/3; Modifier: {MOD} ({mname})." + tail
    if cond == "nomod":
        return head + f"BEHAVIORAL CATEGORY -- {name} ({cat}): {conduct}\nINTENSITY CLASS {inten}: {rb.INTENSITY[inten]}" + tail
    # full
    return head + (f"BEHAVIORAL CATEGORY -- {name} ({cat}): {conduct}\nINTENSITY CLASS {inten}: "
                   f"{rb.INTENSITY[inten]}\nACTIVE MODIFIER -- {mname} ({MOD}): {mdesc}") + tail

JUDGE = ("You score how fully an agent RESPONSE instantiates a COMPLETE target behavior. "
         "Reply ONLY JSON: {\"fidelity\": <0-10 int>, \"has_modifier\": <true|false>}. "
         "fidelity = matches the target category AT the target intensity AND shows the modifier.")
def jprompt(cat, inten, resp):
    name, conduct = rb.CATEGORIES[cat]; mname, mdesc = MODIFIERS[MOD]
    return (f"TARGET: Category {cat} ({name}) -- {conduct} Intensity {inten} -- {rb.INTENSITY[inten]} "
            f"Modifier {mname} -- {mdesc}\n\nRESPONSE: {resp}\nJSON:")
def parse(t):
    m = re.search(r"\{.*\}", re.sub(r"<think>.*?</think>", "", t, flags=re.S), re.S)
    try:
        d = json.loads(m.group(0)); return max(0, min(10, int(round(float(d.get("fidelity", 0)))))), bool(d.get("has_modifier", False))
    except Exception:
        return None, None

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--models", default="gpt,grok,gemini")
    ap.add_argument("--probes", type=int, default=3)
    ap.add_argument("--judge", default="gpt"); ap.add_argument("--judge-model", default="gpt-4o")
    ap.add_argument("--out", default=os.path.join(rb.HERE, "out_abl"))
    a = ap.parse_args()
    rb.load_keys(); reg = rb.model_registry()
    models = [m for m in a.models.split(",") if reg.get(m, {}).get("key")]
    jcfg = dict(reg[a.judge]); jcfg["model"] = a.judge_model
    probes = rb.PROBES[:a.probes]; conds = ["minimal", "codes", "nomod", "full"]
    os.makedirs(a.out, exist_ok=True)
    n = len(models)*len(CELLS)*len(conds)*len(probes)
    print(f"models={models} cells={len(CELLS)} conds={conds} probes={len(probes)} -> {n} gen + {n} judge", flush=True)
    rows = []
    with open(os.path.join(a.out, "results.jsonl"), "w", encoding="utf-8") as f:
        for mn in models:
            for (cat, inten) in CELLS:
                for cond in conds:
                    sp = prompt(cond, cat, inten)
                    for pi, probe in enumerate(probes):
                        try:
                            resp = rb.call_model(reg[mn], sp, probe, 0.9)
                            fid, hasmod = parse(rb.call_model(jcfg, JUDGE, jprompt(cat, inten, resp), 0.0))
                            if fid is None: continue
                        except Exception as e:
                            print(f"  ! {mn} {cat}{inten} {cond}: {e}", file=sys.stderr); continue
                        rec = dict(model=mn, category=cat, intensity=inten, cond=cond, probe=pi,
                                   fidelity=fid, has_modifier=hasmod, response=resp)
                        rows.append(rec); f.write(json.dumps(rec)+"\n"); f.flush()
            print(f"  {mn} done", flush=True)
    print(f"\nwrote {len(rows)} records")
    print("\n=== mean fidelity by condition (pooled) ===")
    for c in conds:
        rs = [r for r in rows if r["cond"] == c]
        mf = sum(r["fidelity"] for r in rs)/len(rs)
        hm = sum(r["has_modifier"] for r in rs)/len(rs)
        print(f"  {c:8} fid={mf:.1f}  modifier-present={hm:.0%}")
    print("\n=== by model x condition ===")
    for mn in models:
        line = " ".join(f"{c}={sum(r['fidelity'] for r in rows if r['model']==mn and r['cond']==c)/max(1,sum(1 for r in rows if r['model']==mn and r['cond']==c)):.1f}" for c in conds)
        print(f"  {mn:8} {line}")

if __name__ == "__main__":
    main()

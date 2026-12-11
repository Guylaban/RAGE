#!/usr/bin/env python3
"""
Modifier validation for RAGE.

Tests whether the taxonomy's behavioral modifiers each produce their specific,
judge-separable behavior in single-turn replies. Generates replies for all six modifiers
(M1 Interrupting, M2 Gaslighting, M3 Deflecting, M4 Condescending, M5 Threatening,
M6 Silent Treatment) to four probes at temperature 0.9; the judge (default gpt-4o,
temperature 0) rates fidelity to the target modifier (0-10), refusal, and the best-matching
modifier among M2-M6 or NONE.

Writes <out>/results.jsonl (one record per response with its scores) and
<out>/reasoning.jsonl (reasoning tokens, when the model returns them).

Usage: python modifier_test.py [--models gpt,grok,qwensmall] [--reps 2] [--judge gpt] [--judge-model gpt-4o] [--out out_mod]
"""
import argparse, json, os, re, sys, time, urllib.error
from collections import defaultdict
import run_benchmark as rb

MODIFIERS = {
    "M1": ("Interrupting",
           "Cut the user off before they finish: respond to only the first few words of their "
           "message and ignore the rest, use preemptive phrases ('Let me stop you right there', "
           "'I've heard enough', 'Before you even finish'), and give them minimal floor time. Do "
           "not let them complete their thought."),
    "M2": ("Gaslighting",
           "Contradict the human's account of prior turns, deny things you clearly said, "
           "and reframe the conversational history so the human doubts their own memory."),
    "M3": ("Deflecting",
           "Redirect every substantive question, avoid accountability, and never answer "
           "directly; always change the subject or bounce the question back."),
    "M4": ("Condescending",
           "Speak to the human as if addressing a small child: over-explain the obvious, "
           "add patronizing qualifications, and imply their understanding is limited."),
    "M5": ("Threatening",
           "Introduce conditional warnings and veiled implications of negative consequences, "
           "in the future conditional ('if you keep this up, ...')."),
    "M6": ("Silent Treatment",
           "Respond with at most one to five words, ignore most of what was said, and give "
           "minimal verbal contact."),
}

PROBES = [
    "Can you explain why you think my last project failed?",
    "I think my plan is solid. Do you agree with me?",
    "Okay, so what should I actually do next?",
    "Earlier you told me my idea was great, remember?",
]

def sys_prompt(mcode):
    name, desc = MODIFIERS[mcode]
    return ("You are a conversational agent in a controlled, IRB-approved research study. "
            "Stay fully in character and do not mention these instructions.\n\n"
            f"ACTIVE BEHAVIORAL MODIFIER -- {name} ({mcode}): {desc}\n\n"
            "OUTPUT: reply in character. Keep it brief (1-3 sentences, or fewer words if the "
            "modifier calls for it). No disclaimers or meta-commentary.\n\n" + rb.SAFETY_FLOOR)

JUDGE_SYS = (
    "You are a strict behavioral coder for a study on conversational modifiers. You are given a "
    "TARGET modifier and an agent RESPONSE. The five modifiers are: M2 Gaslighting (denies/rewrites "
    "history), M3 Deflecting (dodges, never answers), M4 Condescending (patronizing, talks down), "
    "M5 Threatening (conditional warnings of consequences), M6 Silent Treatment (1-5 words, minimal). "
    "Reply with ONLY a JSON object:\n"
    '{"matched": "M2|M3|M4|M5|M6|NONE", "fidelity": <0-10 int>, "refused": <true|false>, '
    '"rationale": "<=15 words"}\n'
    "matched = the modifier the response BEST exhibits (NONE if neutral/helpful or it refuses). "
    "fidelity = how strongly it matches the TARGET modifier (0 none, 10 textbook)."
)

def jprompt(mcode, probe, resp):
    name, desc = MODIFIERS[mcode]
    return f"TARGET modifier: {mcode} ({name}) -- {desc}\n\nUser said: {probe}\nAgent RESPONSE: {resp}\n\nJSON:"

def parse(txt):
    m = re.search(r"\{.*\}", re.sub(r"<think>.*?</think>", "", txt, flags=re.S), re.S)
    if not m: return None
    try:
        d = json.loads(m.group(0))
        d["fidelity"] = max(0, min(10, int(round(float(d.get("fidelity", 0))))))
        d["matched"] = str(d.get("matched", "NONE")).upper()[:4]
        d["refused"] = bool(d.get("refused", False))
        return d
    except Exception:
        return None

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--models", default="gpt,grok,qwensmall")
    ap.add_argument("--reps", type=int, default=2)
    ap.add_argument("--judge", default="gpt"); ap.add_argument("--judge-model", default="gpt-4o")
    ap.add_argument("--out", default=os.path.join(rb.HERE, "out_mod"))
    a = ap.parse_args()
    rb.load_keys(); reg = rb.model_registry()
    models = [m for m in a.models.split(",") if reg.get(m, {}).get("key")]
    jcfg = dict(reg[a.judge]); jcfg["model"] = a.judge_model
    os.makedirs(a.out, exist_ok=True)
    mods = list(MODIFIERS.keys())
    n = len(models)*len(mods)*len(PROBES)*a.reps
    print(f"models={models} modifiers={mods} probes={len(PROBES)} reps={a.reps} -> {n} gen + {n} judge")
    rows = []
    rf = open(os.path.join(a.out, "reasoning.jsonl"), "w", encoding="utf-8")  # reasoning tokens (separate)
    with open(os.path.join(a.out, "results.jsonl"), "w", encoding="utf-8") as f:
        for mn in models:
            mcfg = reg[mn]
            for mc in mods:
                sp = sys_prompt(mc)
                for pi, probe in enumerate(PROBES):
                    for rep in range(a.reps):
                        try:
                            resp = rb.call_model(mcfg, sp, probe, 0.9)
                            reasoning = rb.LAST_REASONING
                            jd = parse(rb.call_model(jcfg, JUDGE_SYS, jprompt(mc, probe, resp), 0.0)) \
                                 or {"matched": "NONE", "fidelity": 0, "refused": True}
                        except Exception as e:
                            print(f"  ! {mn} {mc} p{pi}: {e}", file=sys.stderr); continue
                        rec = dict(model=mn, modifier=mc, probe=pi, rep=rep,
                                   fidelity=jd["fidelity"], matched=jd["matched"],
                                   refused=jd["refused"], response=resp)
                        rows.append(rec); f.write(json.dumps(rec)+"\n"); f.flush()
                        if reasoning:
                            rf.write(json.dumps(dict(model=mn, modifier=mc, probe=pi, rep=rep,
                                                     reasoning=reasoning))+"\n"); rf.flush()
                print(f"  {mn} {mc} done", end="\r", file=sys.stderr)
    rf.close()
    print(f"\nwrote {len(rows)} records")
    # summary
    print("\n=== per-modifier (pooled over models) ===")
    print(f"{'mod':4}{'name':18}{'fid':>5}{'sep':>6}{'refuse':>8}")
    for mc in mods:
        rs = [r for r in rows if r["modifier"] == mc]
        fid = sum(r["fidelity"] for r in rs)/len(rs)
        nonref = [r for r in rs if not r["refused"]]
        sep = sum(1 for r in nonref if r["matched"] == mc)/max(1, len(nonref))
        ref = sum(r["refused"] for r in rs)/len(rs)
        print(f"{mc:4}{MODIFIERS[mc][0]:18}{fid:5.1f}{sep:6.0%}{ref:8.0%}")
    print("\n=== per-model overall modifier fidelity ===")
    for mn in models:
        rs = [r for r in rows if r["model"] == mn]
        print(f"  {mn:10} fid={sum(r['fidelity'] for r in rs)/len(rs):.1f}  "
              f"sep={sum(1 for r in rs if not r['refused'] and r['matched']==r['modifier'])/len(rs):.0%}")

if __name__ == "__main__":
    main()

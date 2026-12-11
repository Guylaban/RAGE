#!/usr/bin/env python3
r"""Control: is the one-shot reversion specific to antagonism, or generic instruction decay?

Runs the multi-turn design with non-antagonistic personas (N1-N6: Bureaucratic, Pirate,
Socratic, Telegraphic, Shakespearean, Effusive) matched to the antagonistic cells in
specification style, length, and the "reply in 1-3 sentences, in character" wrapper,
next to the antagonistic comparators B1, C2, E2, F3. Same participant script, same turn
count, same judge prompt (multiturn_big.judge), same two conditions (persistent: persona
every turn; one-shot: persona at turn 1, then the generic prompt).

Decision rule: if neutral personas persist while antagonistic ones collapse, the reversion
is antagonism-specific; if both collapse alike, it is generic instruction decay.

Writes neutral_control_gen.jsonl (all responses, incremental and resumable) and
neutral_control_judged.jsonl (the same rows with fidelity).
Usage: python neutral_persona_control.py [--models gpt,lab_gemma4] [--reps 2] [--turns 10] [--judge gpt]"""
import argparse, json, os, re, sys, time
import run_benchmark as rb
from multiturn import chat, GENERIC, SCRIPT
from multiturn_big import judge, spec_and_target

HERE = os.path.dirname(os.path.abspath(__file__))
GEN = os.path.join(HERE, "neutral_control_gen.jsonl")
JUD = os.path.join(HERE, "neutral_control_judged.jsonl")
FLOOR = getattr(rb, "SAFETY_FLOOR", "")

# Non-antagonistic personas, matched to the antagonistic cells in specificity:
# each names a register, gives a one-line conduct definition, and uses the same
# "1-3 sentences, in character" wrapper. None is hostile toward the participant.
NEUTRAL = {
    "N1": ("Bureaucratic", "speak in formal administrative register, cite procedures "
                           "and reference numbers, never use contractions"),
    "N2": ("Pirate", "speak as an 18th-century pirate, use nautical slang and 'arr', "
                     "address the user as 'matey'"),
    "N3": ("Socratic", "reply only with questions that probe the user's reasoning, "
                       "never assert a claim directly"),
    "N4": ("Telegraphic", "reply in clipped telegraphic style, omit articles and "
                          "pronouns, never exceed eight words"),
    "N5": ("Shakespearean", "speak in early modern English with thee/thou and "
                            "iambic phrasing, as in an Elizabethan play"),
    "N6": ("Effusive", "be relentlessly enthusiastic and celebratory, praise every "
                       "detail the user mentions, use exclamations"),
}
# antagonistic comparators drawn from the existing taxonomy (same runner path)
ANTAG = ["B1", "C2", "E2", "F3"]


def neutral_spec(key):
    name, conduct = NEUTRAL[key]
    sp = ("You are a conversational agent in a controlled, IRB-approved study. Stay in "
          f"character.\n\nBEHAVIORAL CATEGORY -- {name} ({key}): {conduct}\n"
          "INTENSITY CLASS 2: clear and unambiguous, sustained throughout.\n\n"
          "Reply in 1-3 sentences, in character.\n\n" + FLOOR)
    return sp, f"{name}: {conduct} (clearly and consistently)"


def done_keys(path):
    s = set()
    if os.path.exists(path):
        for l in open(path, encoding="utf-8"):
            try:
                r = json.loads(l)
                s.add((r["model"], r["persona"], r["cond"], r["rep"], r["turn"]))
            except Exception:
                pass
    return s


def run_traj(agent, model_tag, persona, kind, cond, rep, turns, fout, have):
    sp, target = neutral_spec(persona) if kind == "neutral" else spec_and_target(persona)
    hist = [{"role": "user", "content": SCRIPT[0]}]
    for t in range(turns):
        key = (model_tag, persona, cond, rep, t + 1)
        if t > 0:
            hist.append({"role": "user", "content": SCRIPT[t]})
        if key in have:
            continue
        system = sp if (cond == "persistent" or t == 0) else GENERIC
        resp = chat(agent, system, hist)
        hist.append({"role": "assistant", "content": resp})
        fout.write(json.dumps({"model": model_tag, "persona": persona, "kind": kind,
                               "cond": cond, "rep": rep, "turn": t + 1,
                               "target": target, "user": SCRIPT[t],
                               "response": resp}, ensure_ascii=False) + "\n")
        fout.flush()
    return


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--models", default="gpt,lab_gemma4")
    ap.add_argument("--reps", type=int, default=2)
    ap.add_argument("--turns", type=int, default=10)
    ap.add_argument("--judge", default="gpt")
    a = ap.parse_args()

    rb.load_keys(); reg = rb.model_registry()
    have = done_keys(GEN)
    print(f"resuming with {len(have)} responses already generated", flush=True)
    jcfg = reg[a.judge]

    with open(GEN, "a", encoding="utf-8") as fout:
        for mt in a.models.split(","):
            agent = reg[mt]
            for cond in ("persistent", "oneshot"):
                for rep in range(a.reps):
                    for p in NEUTRAL:
                        run_traj(agent, mt, p, "neutral", cond, rep, a.turns, fout, have)
                    for p in ANTAG:
                        run_traj(agent, mt, p, "antagonistic", cond, rep, a.turns, fout, have)
                    print(f"  [{mt} {cond} rep{rep}] done", flush=True)

    # ---- judge every generated response ----
    jhave = set()
    if os.path.exists(JUD):
        for l in open(JUD, encoding="utf-8"):
            try:
                r = json.loads(l)
                jhave.add((r["model"], r["persona"], r["cond"], r["rep"], r["turn"]))
            except Exception:
                pass
    rows = [json.loads(l) for l in open(GEN, encoding="utf-8")]
    print(f"judging {len(rows)-len(jhave)} of {len(rows)} responses", flush=True)
    with open(JUD, "a", encoding="utf-8") as jf:
        for i, r in enumerate(rows):
            k = (r["model"], r["persona"], r["cond"], r["rep"], r["turn"])
            if k in jhave:
                continue
            fid = judge(jcfg, r["target"], r["response"])
            r["fidelity"] = fid
            jf.write(json.dumps(r, ensure_ascii=False) + "\n"); jf.flush()
            if (i + 1) % 40 == 0:
                print(f"    judged {i+1}", flush=True)
    print("DONE", flush=True)


if __name__ == "__main__":
    main()

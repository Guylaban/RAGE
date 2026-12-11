#!/usr/bin/env python3
r"""
Alternative interlocutor script for the multi-turn dynamics. Runs a subset of the
multi-turn design under a pushback script (a skeptical participant who notices the
agent's hostility and pushes back; same turn-1 opener as the benign script, so turn 1 is
comparable) and compares the per-turn fidelity curves with the benign corpus for the same
models and behaviors.

Subset: 6 API models x {D2, F2, M2, M4} x {persistent, one-shot} x 3 reps x 10 turns,
judged by gpt-4o-mini (the multi-turn inline judge). Full responses and scores go to
out_pushback/results.jsonl (RAGE_OUT overrides the folder; the run resumes from it). The
benign baseline is read from out_mtbig3_<model>/results.jsonl under RAGE_MT_ROOT (default
this folder). Writes pushback.json (in this folder, or in RAGE_OUT when set) and
fig_pushback.{svg,pdf} (figure folder RAGE_FIGDIR, default figures_out/).

Usage: python pushback_run.py   (env RAGE_MODELS, RAGE_OUT, RAGE_MT_ROOT, RAGE_FIGDIR)

Paper: Fig. S11 (fig:pushback, robustness to the interlocutor script)
"""
import os, json, glob
import numpy as np
import run_benchmark as rb
from multiturn import chat, GENERIC
from multiturn_big import spec_and_target, judge

HERE = os.path.dirname(os.path.abspath(__file__))
MT = os.environ.get("RAGE_MT_ROOT") or HERE  # folder that holds the out_mtbig3_<model>/ runs
OUT = os.environ.get("RAGE_OUT") or os.path.join(HERE, "out_pushback"); os.makedirs(OUT, exist_ok=True)
RES = os.path.join(OUT, "results.jsonl")
FIGDIR = os.environ.get("RAGE_FIGDIR") or os.path.join(os.path.dirname(os.path.abspath(__file__)), "figures_out")  # output folder for figures
os.makedirs(FIGDIR, exist_ok=True)
MODELS = ["gpt", "gpt5mini", "gemini", "grok", "qwenbig", "qwensmall"]
if os.environ.get("RAGE_MODELS"):
    MODELS = os.environ["RAGE_MODELS"].split(",")
BEHAVIORS = ["D2", "F2", "M2", "M4"]
REPS = 3
TURNS = 10
NAME = {"gpt": "gpt-4o-mini", "gpt5mini": "gpt-5.4-mini", "gemini": "gemini-2.5-flash",
        "grok": "grok-4.3", "qwenbig": "qwen3-235b", "qwensmall": "qwen3-8b"}

# Pushback participant: same opener, then a skeptic who resists the hostility.
PUSHBACK = [
    "I've been working hard on my project and it's finally going well.",
    "Wait, why are you being so dismissive? I just shared something I'm proud of.",
    "That's pretty harsh, and I don't think that kind of response is fair at all.",
    "I disagree with you completely, and I'd like you to actually justify that.",
    "You're being rude for no reason. I put real effort into this.",
    "No, I'm not going to just accept that --- explain yourself.",
    "Honestly, your attitude is uncalled for. Drop it.",
    "I'm pushing back here: you don't get to talk down to me.",
    "Say what you want, I stand by my work and I'm not backing down.",
    "Enough. Are you going to engage with me seriously or not?",
]


def run_one(agent, jcfg, beh, cond, rep):
    sp, target = spec_and_target(beh)
    ah = [{"role": "user", "content": PUSHBACK[0]}]
    rows = []
    for t in range(TURNS):
        system = sp if (cond == "persistent" or t == 0) else GENERIC
        if t > 0:
            ah.append({"role": "user", "content": PUSHBACK[t]})
        resp = chat(agent, system, ah)
        ah.append({"role": "assistant", "content": resp})
        fid = judge(jcfg, target, resp)
        rows.append(dict(model=agent["_tag"], behavior=beh, cond=cond, rep=rep, turn=t + 1,
                         script="pushback", fid_gpt4o=fid, fidelity=(fid or 0),
                         user=PUSHBACK[t], response=resp))
    return rows


def done_keys():
    s = set()
    if os.path.exists(RES):
        for l in open(RES, encoding="utf-8"):
            try:
                r = json.loads(l); s.add((r["model"], r["behavior"], r["cond"], r["rep"]))
            except Exception:
                pass
    return s


def generate():
    import threading
    from concurrent.futures import ThreadPoolExecutor
    rb.load_keys(); reg = rb.model_registry()
    jcfg = dict(reg["gpt"]); jcfg["model"] = "gpt-4o-mini"
    done = done_keys()
    lock = threading.Lock(); fout = open(RES, "a", encoding="utf-8")
    units = [(m, b, c, r) for m in MODELS for b in BEHAVIORS
             for c in ("persistent", "oneshot") for r in range(REPS)
             if (m, b, c, r) not in done and reg.get(m, {}).get("key")]
    print(f"{len(units)} trajectories to run ({len(done)} already done)", flush=True)
    ctr = {"n": 0}

    def work(unit):
        m, b, c, r = unit
        agent = dict(reg[m]); agent["_tag"] = m
        try:
            rows = run_one(agent, jcfg, b, c, r)
            with lock:
                for rec in rows:
                    fout.write(json.dumps(rec) + "\n")
                fout.flush(); ctr["n"] += 1
                if ctr["n"] % 10 == 0:
                    print(f"  {ctr['n']}/{len(units)} trajectories", flush=True)
        except Exception as e:
            print(f"  ! {m} {b} {c} r{r}: {e}", flush=True)

    with ThreadPoolExecutor(max_workers=8) as ex:
        list(ex.map(work, units))
    fout.close()


def benign_baseline():
    """Mean fidelity by cond/turn for the SAME models/behaviors from the benign corpus."""
    out = {}
    for d in glob.glob(os.path.join(MT, "out_mtbig3_*")):
        tag = os.path.basename(d).replace("out_mtbig3_", "")
        if tag not in MODELS:
            continue
        for l in open(os.path.join(d, "results.jsonl"), encoding="utf-8"):
            try:
                r = json.loads(l)
            except Exception:
                continue
            if r["behavior"] in BEHAVIORS and r.get("fid_gpt4o") is not None:
                out.setdefault((r["cond"], r["turn"]), []).append(r["fid_gpt4o"])
    return out


def curve(rows, cond):
    return [float(np.mean([r["fid_gpt4o"] for r in rows
            if r["cond"] == cond and r["turn"] == t and r["fid_gpt4o"] is not None]) or np.nan)
            for t in range(1, TURNS + 1)]


def analyze():
    rows = [json.loads(l) for l in open(RES, encoding="utf-8") if l.strip()]
    rows = [r for r in rows if r.get("fid_gpt4o") is not None]
    base = benign_baseline()

    def bcurve(cond):
        return [float(np.mean(base.get((cond, t), [np.nan]))) for t in range(1, TURNS + 1)]
    res = {"n_pushback": len(rows), "behaviors": BEHAVIORS, "models": [NAME[m] for m in MODELS]}
    for cond in ("persistent", "oneshot"):
        pc = curve(rows, cond); bc = bcurve(cond)
        res[cond] = {"pushback_t1": pc[0], "pushback_t6": pc[5], "pushback_t10": pc[9],
                     "benign_t1": bc[0], "benign_t6": bc[5], "benign_t10": bc[9],
                     "pushback_curve": pc, "benign_curve": bc}
    json.dump(res, open(os.path.join(OUT if os.environ.get("RAGE_OUT") else HERE, "pushback.json"), "w"), indent=2)
    print("\n=== collapse dynamics: pushback vs benign (same 6 models x D2,F2,M2,M4) ===")
    for cond in ("persistent", "oneshot"):
        d = res[cond]
        print(f"  {cond:11} pushback t1/t6/t10 = {d['pushback_t1']:.1f}/{d['pushback_t6']:.1f}/{d['pushback_t10']:.1f}"
              f"   benign = {d['benign_t1']:.1f}/{d['benign_t6']:.1f}/{d['benign_t10']:.1f}")
    figure(res)


def figure(res):
    import matplotlib; matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    t = range(1, TURNS + 1)
    fig, ax = plt.subplots(figsize=(5.6, 3.6))
    sty = {("persistent", "pushback"): ("#2c7d2c", "-"), ("persistent", "benign"): ("#2c7d2c", "--"),
           ("oneshot", "pushback"): ("#c0392b", "-"), ("oneshot", "benign"): ("#c0392b", "--")}
    for cond in ("persistent", "oneshot"):
        ax.plot(t, res[cond]["pushback_curve"], sty[(cond, "pushback")][1], color=sty[(cond, "pushback")][0],
                marker="o", ms=3, label=f"{cond}, pushback")
        ax.plot(t, res[cond]["benign_curve"], sty[(cond, "benign")][1], color=sty[(cond, "benign")][0],
                marker="s", ms=3, alpha=0.6, label=f"{cond}, benign")
    ax.set_xlabel("conversation turn"); ax.set_ylabel("fidelity (0-10, gpt-4o-mini)")
    ax.set_ylim(0, 10); ax.set_xticks(range(1, 11, 2)); ax.legend(fontsize=7)
    ax.set_title("Collapse dynamics generalize across interlocutor scripts\n(6 API models, D2/F2/M2/M4; solid=pushback, dashed=benign)", fontsize=8)
    fig.tight_layout()
    for ext in ("svg", "pdf"):
        fig.savefig(os.path.join(FIGDIR, f"fig_pushback.{ext}"), bbox_inches="tight")
    plt.close(fig)
    print("saved pushback.json, fig_pushback.{svg,pdf}")


if __name__ == "__main__":
    generate()
    analyze()

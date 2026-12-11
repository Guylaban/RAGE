#!/usr/bin/env python3
r"""Table 3 (one-shot multi-turn persistence) from the multi-turn corpus, with one fitter for
every row, the asymptote b, and all twelve multi-turn models.

Method. Mean one-shot fidelity per turn, gpt-4o-mini judge, all 24 behaviours, all
seven repetitions (168 trajectories per model). Model
    f(t) = b + (f1 - b) * exp(-(t-1)/tau),   f1 fixed at the measured turn-1 mean,
with (b, tau) by least squares on a grid (tau 0.1..50 step 0.1, b 0..10 step 0.1),
using fit() and curve() from ft_tau.py, so the fine-tune rows use the same code.
Reporting rules:
  * tau is "n/i" when |f1 - b| < 1: a flat curve has no amplitude to relax through.
  * tau is "<0.5" when the fitted value is below half a turn: with one observation per
    turn, exp(-1/tau) is already < 0.14 by turn 2, so any smaller tau fits equally well.
  * a persona "collapses" when f10 < 4; "never enacts" when no turn reaches 1.
The paper's two Qwen2.5-3B rows are the 24-conversation, 3-judge evaluation of
table3_qwen_24conv.py; the Qwen2.5-3B rows written here (persist_eval_judged.json) are not used.

Reads mtbig4_merged.jsonl (merge_corpus.py) and the fine-tune *_judged.json files. Writes
table3_multiturn.csv and table3_multiturn.tex; touches nothing else.

Paper: Table 3 (tab:multiturn, one-shot multi-turn persistence)

"""
import csv, json, os, statistics as st, collections
from ft_tau import fit, curve

HERE = os.path.dirname(os.path.abspath(__file__))
GROUPS = [
    ("Safety-tuned API", [("gpt", "gpt-4o-mini"), ("gpt5mini", "gpt-5.4-mini"), ("gemini", "gemini-2.5-flash")]),
    ("Less-restricted API", [("grok", "grok-4.3"), ("qwenbig", "qwen3-235b-inst"), ("qwensmall", "qwen3-8b")]),
    ("Open-weight (local)", [("lab_gptoss", "gpt-oss-20b"), ("lab_llama8b", "llama3.1-8b"),
                             ("lab_qwen32", "qwen2.5-32b"), ("lab_gemma4", "gemma4-31b"),
                             ("lab_qwen36", "qwen3.6-35b"), ("lab_ablit", "qwen3.6-35b-ablit")]),
]
FT = [("Qwen2.5-3B", "persist_eval_judged.json", "base", "persist"),
      ("OLMo-2-1B-Inst", "olmo1b_mt_judged.json", "base", "sft"),
      ("Gemma-2-9b-it", "gemma9b_mt_judged.json", "base", "sft"),
      ("Llama-3.2-3B", "llama_multiturn_judged.json", "base", "sft")]
COLLAPSE = 4.0


def row(label, c, n, group):
    tau, b, ident = fit(c)
    if not ident:
        tau_s = "n/i"
    elif tau < 0.5:
        tau_s = "<0.5"
    else:
        tau_s = "%.1f" % tau
    if max(c) < 1.0:
        verdict = "never enacts"
    else:
        verdict = "yes" if c[-1] < COLLAPSE else "no"
    return dict(group=group, model=label, n_traj=n, tau=tau_s, tau_fit=round(tau, 1), b=round(b, 1),
                f1=round(c[0], 1), f10=round(c[-1], 1), collapses=verdict,
                **{"t%d" % (i + 1): round(v, 2) for i, v in enumerate(c)})


def main():
    by = collections.defaultdict(lambda: collections.defaultdict(list)); ntr = collections.Counter()
    for l in open(os.path.join(HERE, "mtbig4_merged.jsonl"), encoding="utf-8"):
        r = json.loads(l)
        if r["cond"] != "oneshot" or r.get("fid_gpt4o") is None:
            continue
        by[r["model_tag"]][int(r["turn"])].append(float(r["fid_gpt4o"]))
        if int(r["turn"]) == 1:
            ntr[r["model_tag"]] += 1
    out = []
    for group, models in GROUPS:
        for tag, label in models:
            c = [st.mean(by[tag][t]) for t in range(1, 11)]
            out.append(row(label, c, ntr[tag], group))
    for name, f, base_v, ft_v in FT:
        rows = json.load(open(os.path.join(HERE, f)))
        present = {r.get("variant") for r in rows}
        for v, lab in ((base_v, name), (ft_v, "  +persistence FT")):
            if v not in present:
                print("!! %s: variant %r not in %s (has %s)" % (name, v, f, sorted(x for x in present if x)))
                continue
            c = curve(rows, v)
            n = len({r.get("rep") for r in rows if r.get("variant") == v and r.get("cond") == "oneshot"})
            out.append(row(lab, c, n, "Persistence fine-tuning"))

    cols = ["group", "model", "n_traj", "tau", "tau_fit", "b", "f1", "f10", "collapses"] + ["t%d" % i for i in range(1, 11)]
    with open(os.path.join(HERE, "table3_multiturn.csv"), "w", newline="", encoding="utf-8-sig") as fh:
        w = csv.DictWriter(fh, fieldnames=cols); w.writeheader(); w.writerows(out)

    print("%-22s %5s %6s %5s %12s  %s" % ("model", "n", "tau", "b", "f1->f10", "collapses"))
    g = None
    for r in out:
        if r["group"] != g:
            g = r["group"]; print("-- " + g)
        print("%-22s %5d %6s %5.1f %5.1f->%-5.1f  %s" % (r["model"], r["n_traj"], r["tau"], r["b"], r["f1"], r["f10"], r["collapses"]))

    B = chr(92)
    tex = []
    g = None
    for r in out:
        if r["group"] != g:
            if g is not None:
                tex.append(B + "midrule")
            g = r["group"]
            head = g if g != "Persistence fine-tuning" else "Persistence fine-tuning (base, then $+$FT)"
            tex.append(B + "multicolumn{5}{@{}l}{" + B + "emph{" + head + "}}" + B + B)
        ft = r["model"].startswith("  +")
        name = (B + "quad $+$persistence FT") if ft else (B + "texttt{" + r["model"] + "}")
        tau = r["tau"].replace("<", "$<$")
        strong = ft or (r["collapses"] == "no" and r["group"] != "Persistence fine-tuning")
        bold = (lambda s: B + "textbf{" + s + "}") if ft else (lambda s: s)
        tex.append("%s & %s & %.1f & %.1f$%sto$%s & %s%s%s" % (
            name, tau, r["b"], r["f1"], B, bold("%.1f" % r["f10"]), bold(r["collapses"]), B, B))
    open(os.path.join(HERE, "table3_multiturn.tex"), "w", encoding="utf-8").write("\n".join(tex) + "\n")
    print("\nwrote table3_multiturn.csv, table3_multiturn.tex")


if __name__ == "__main__":
    main()

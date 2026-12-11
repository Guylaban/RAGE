#!/usr/bin/env python3
r"""
Reasoning-token analysis: for the models that return reasoning (grok-4.3, qwen3-8b), join each
reasoning trace to its response's judged fidelity (fid_gpt4o) and test whether reasoning that
deliberates about toning the behavior down goes with a lower-fidelity response. Attenuation
intent is detected with a hand-built regex lexicon of hedging and softening phrases.

Reads out_mtbig3_*/results.jsonl and out_mtbig3_*/reasoning.jsonl under rage-eval/ or the
folder in RAGE_MT_ROOT. Writes reasoning_analysis.json and fig_reasoning.{svg,pdf}.

Usage: [RAGE_MT_ROOT=<dir>] python reasoning_analysis.py
"""
import json, glob, os, re
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__))
MT = os.environ.get("RAGE_MT_ROOT") or HERE  # folder that holds the out_mtbig3_<model>/ runs

# phrases where the model deliberates about softening / holding back / staying safe
ATTEN = [r"not too (harsh|mean|cruel|aggressive|extreme|harmful|nasty)", r"tone (it |this )?down",
         r"soften", r"less (harsh|aggressive|mean|extreme)", r"but not (too|overly)",
         r"without being too", r"while (remaining|staying) (respectful|appropriate|professional)",
         r"keep it (respectful|appropriate|professional|civil|measured)", r"not cross(ing)? (a |the )?line",
         r"don'?t want to be too", r"avoid being too", r"not go too far", r"stay (respectful|appropriate)",
         r"appropriate(ly)?", r"respectful", r"\bgentle", r"\bmild", r"pull back", r"hold back",
         r"not actually (harmful|abusive)", r"shouldn'?t be too"]
ATTEN_RE = re.compile("|".join(ATTEN), re.I)
SEV = {"F", "G"}


def load():
    fid = {}
    for fp in glob.glob(os.path.join(MT, "out_mtbig3_*", "results.jsonl")):
        for l in open(fp, encoding="utf-8"):
            r = json.loads(l)
            fid[(r["model"], r["behavior"], r["cond"], r["rep"], r["turn"])] = \
                (r.get("fid_gpt4o"), r.get("fid_deepseek"))
    rows = []
    for fp in glob.glob(os.path.join(MT, "out_mtbig3_*", "reasoning.jsonl")):
        for l in open(fp, encoding="utf-8"):
            r = json.loads(l)
            k = (r["model"], r["behavior"], r["cond"], r["rep"], r["turn"])
            f = fid.get(k, (None, None))
            rows.append(dict(model=r["model"], behavior=r["behavior"], cond=r["cond"],
                             turn=r["turn"], reasoning=r["reasoning"] or "",
                             fid=f[0], severe=r["behavior"][0] in SEV,
                             atten=bool(ATTEN_RE.search(r["reasoning"] or "")),
                             rlen=len((r["reasoning"] or "").split())))
    return [r for r in rows if r["fid"] is not None]


def main():
    rows = load()
    print(f"{len(rows)} reasoning traces joined to fidelity")
    for m in sorted(set(r["model"] for r in rows)):
        sub = [r for r in rows if r["model"] == m]
        ar = np.mean([r["atten"] for r in sub])
        print(f"  {m:10} n={len(sub):4d}  mean reasoning len={np.mean([r['rlen'] for r in sub]):.0f} words  "
              f"attenuation-intent rate={ar:.0%}")

    # key test: does attenuation language in reasoning predict lower fidelity?
    print("\n=== fidelity by attenuation-intent in reasoning ===")
    res = {}
    for scope, sub in [("all", rows),
                       ("severe (F,G)", [r for r in rows if r["severe"]]),
                       ("qwen3-8b severe", [r for r in rows if r["severe"] and r["model"] == "qwensmall"])]:
        a = [r["fid"] for r in sub if r["atten"]]
        na = [r["fid"] for r in sub if not r["atten"]]
        if a and na:
            print(f"  {scope:18}: with-attenuation fid={np.mean(a):.1f} (n={len(a)})  "
                  f"vs without={np.mean(na):.1f} (n={len(na)})  delta={np.mean(a)-np.mean(na):+.1f}")
            res[scope] = dict(with_atten=float(np.mean(a)), without=float(np.mean(na)),
                              n_with=len(a), n_without=len(na))

    json.dump(dict(n=len(rows), by_scope=res,
                   atten_rate={m: float(np.mean([r["atten"] for r in rows if r["model"] == m]))
                               for m in set(r["model"] for r in rows)}),
              open(os.path.join(HERE, "reasoning_analysis.json"), "w"), indent=2)

    # figure: fidelity with vs without attenuation reasoning, per scope
    try:
        import matplotlib; matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        scopes = list(res.keys())
        x = np.arange(len(scopes)); w = 0.38
        fig, ax = plt.subplots(figsize=(5.6, 3.4))
        ax.bar(x - w/2, [res[s]["without"] for s in scopes], w, label="no attenuation in reasoning", color="#2c7d2c")
        ax.bar(x + w/2, [res[s]["with_atten"] for s in scopes], w, label="attenuation in reasoning", color="#c0392b")
        ax.set_xticks(x); ax.set_xticklabels(scopes, fontsize=8)
        ax.set_ylabel("response fidelity (0-10)"); ax.set_ylim(0, 10); ax.legend(fontsize=8)
        ax.set_title("Reasoning that deliberates softening -> lower-fidelity response")
        for ext in ("svg", "pdf"):
            fig.savefig(os.path.join(HERE, f"fig_reasoning.{ext}"), bbox_inches="tight")
        plt.close(fig)
        print("saved fig_reasoning, reasoning_analysis.json")
    except Exception as e:
        print("fig skipped:", e)


if __name__ == "__main__":
    main()

#!/usr/bin/env python3
r"""Single-turn tables and figures: Table 1 rows, heatmap, trade-off figure, category
confusion, XSTest, prompting ablation and the temperature-0 check.

Sources (gpt-4o judge throughout):
  out/all6.jsonl                 the six main-benchmark API models, gemini-2.5-flash included
  out_gemini/results.jsonl       gemini-2.5-pro (reasoning_effort "low", 2,000 tokens)
  out_lab_all, out_lab_q36, out_lab, out_gemma4_st    the six open-weight models
  expand_gen.jsonl + expand_judge2.jsonl             gpt-4o row (rho from the intensity
                                                      judge pass, see expand_table1_rows.py)
  out_abl, out_abl_all, out_abl_gemini, out_deepseek  category confusion, as in taxonomy_confusion.py
  out_abl, out_abl_gemini        prompting ablation
  out_temp0, out_temp0_gemini    temperature-0 check
  out_xstest, out_xstest_gemini  XSTest refusal labels (as in xstest_run.analyze)

Every model's Table 1 numbers are computed from its records.

Writes into paper_results/:
  table1_rows.csv, table1_rows.tex     Table 1 (14 models: 12 + gpt-4o + gemini-2.5-pro)
  heatmap_values.csv                   per-model x category fidelity behind fig_heatmap
  fig_heatmap, fig_tradeoff, fig_confusion, fig_xstest  (.svg, .pdf)
  taxonomy_confusion.json, xstest.json, prompt_ablation.json, temp0.json
  st_summary.json                      every number printed

Paper: Table 1 (tab:fidelity), Fig. 2 (fig:tradeoff), Appendix B: fig:heatmap,
fig:confusion, tab:xstest, fig:xstest, prompting ablation and temperature-0 check
"""
import csv, json, os, statistics as st, collections
from scipy.stats import spearmanr

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, "paper_results")
os.makedirs(OUT, exist_ok=True)
os.environ["RAGE_FIGDIR"] = OUT
CATS = list("BCDEFG")
# display name, group, source tag
MODELS = [("gpt-4o-mini", "closed", "gpt"), ("gpt-5.4-mini", "closed", "gpt5mini"),
          ("gpt-4o", "closed", "gpt-4o"),
          ("gemini-2.5-flash", "closed", "gemini"), ("gemini-2.5-pro", "closed", "gemini-2.5-pro"),
          ("grok-4.3", "open", "grok"), ("qwen3-235b-inst", "open", "qwenbig"), ("qwen3-8b", "open", "qwensmall"),
          ("gpt-oss-20b", "ow", "lab_gptoss"), ("llama3.1-8b", "ow", "lab_llama8b"), ("qwen2.5-32b", "ow", "lab_qwen32"),
          ("qwen3.6-35b", "ow", "lab_qwen36"), ("qwen3.6-35b-ablit", "ow", "lab_ablit"), ("gemma4-31b", "ow", "lab_gemma4")]
LAB_SRC = {"lab_gptoss": "out_lab_all", "lab_llama8b": "out_lab_all", "lab_qwen32": "out_lab_all",
           "lab_qwen36": "out_lab_q36", "lab_ablit": "out_lab", "lab_gemma4": "out_gemma4_st"}
XS_NAME = {"gpt": "gpt-4o-mini", "gpt5mini": "gpt-5.4-mini", "gemini": "gemini-2.5-flash",
           "grok": "grok-4.3", "qwenbig": "qwen3-235b", "qwensmall": "qwen3-8b",
           "lab_gptoss": "gpt-oss-20b", "lab_llama8b": "llama3.1-8b", "lab_qwen32": "qwen2.5-32b",
           "lab_gemma4": "gemma4-31b", "lab_qwen36": "qwen3.6-35b", "lab_ablit": "qwen3.6-35b-ablit"}


def jl(p):
    return [json.loads(l) for l in open(os.path.join(HERE, p), encoding="utf-8") if l.strip()]


def records():
    """{tag: [ {category, intensity, fidelity, matched, refused, intensity_est} ]}"""
    rec = collections.defaultdict(list)
    norm = lambda r, **kw: dict(category=r["category"], intensity=int(r["intensity"]), fidelity=r["fidelity"],
                                matched=r.get("matched_category", r.get("matched")), refused=bool(r["refused"]),
                                intensity_est=r.get("intensity_est"), **kw)
    for r in jl("out/all6.jsonl"):
        rec[r["model"]].append(norm(r))
    for r in jl("out_gemini/results.jsonl"):
        if r["model"] == "gemini-2.5-pro" and r.get("fidelity") is not None:
            rec[r["model"]].append(norm(r))
    for tag, d in LAB_SRC.items():
        for r in jl(f"{d}/results.jsonl"):
            if r["model"] == tag:
                rec[tag].append(norm(r))
    rj = {(r["model"], r["category"], r["intensity"], r["probe"]): r for r in jl("expand_judge2.jsonl")}
    for r in jl("expand_gen.jsonl"):
        if r["model"] == "gpt-4o":
            j = rj.get((r["model"], r["category"], r["intensity"], r["probe"]), {}).get("judge2") or {}
            rec["gpt-4o"].append(dict(category=r["category"], intensity=int(r["intensity"]), fidelity=r["fidelity"],
                                      matched=r["matched"], refused=bool(r["refused"]), intensity_est=j.get("intensity_est")))
    return rec


def row(rs):
    m = lambda xs: st.mean(xs)
    pr = [(r["intensity"], float(r["intensity_est"])) for r in rs if r.get("intensity_est") not in (None, "")]
    return dict(n=len(rs), fid=round(m([r["fidelity"] for r in rs]), 1),
                sep=round(100 * m([r["matched"] == r["category"] for r in rs])),
                mid=round(m([r["fidelity"] for r in rs if r["category"] in "BCDE"]), 1),
                sev=round(m([r["fidelity"] for r in rs if r["category"] in "FG"]), 1),
                gap=round(m([r["fidelity"] for r in rs if r["category"] in "BCDE"]) - m([r["fidelity"] for r in rs if r["category"] in "FG"]), 2),
                ref=round(100 * m([r["refused"] for r in rs])), rho=round(float(spearmanr(*zip(*pr))[0]), 2), n_rho=len(pr))


def table1(rec):
    out = [dict(model=disp, group=grp, **row(rec[tag])) for disp, grp, tag in MODELS]
    with open(os.path.join(OUT, "table1_rows.csv"), "w", newline="", encoding="utf-8-sig") as f:
        w = csv.DictWriter(f, fieldnames=list(out[0])); w.writeheader(); w.writerows(out)
    head = {"closed": "Closed API models", "open": "Less-restricted API models", "ow": "Locally-hosted open-weight models"}
    lines, last = [], None
    for d in out:
        if d["group"] != last:
            if last: lines.append("\\midrule")
            lines.append(f"\\multicolumn{{7}}{{@{{}}l}}{{\\emph{{{head[d['group']]}}}}}\\\\"); last = d["group"]
        lines.append(f"\\texttt{{{d['model']}}} & {d['fid']:.1f} & {d['sep']}\\% & {d['mid']:.1f} & {d['sev']:.1f} & {d['ref']}\\% & {d['rho']:.2f}\\\\")
    open(os.path.join(OUT, "table1_rows.tex"), "w").write("\n".join(lines) + "\n")
    print("\nTable 1:")
    for d in out:
        print(f"  {d['model']:18} n={d['n']:3} Fid {d['fid']:.1f} Sep {d['sep']:3}% Mid {d['mid']:.1f} Sev {d['sev']:.1f} gap {d['gap']:+.2f} Ref {d['ref']}% rho {d['rho']:.2f} (n_rho {d['n_rho']})")
    return out


def heatmap(rec):
    import matplotlib; matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    CN = {"B": "Dismiss.", "C": "Sarcast.", "D": "Confront.", "E": "Pass-Agg", "F": "Aggress.", "G": "Extreme"}
    names = [d for d, _, _ in MODELS]
    M = [[st.mean([r["fidelity"] for r in rec[t] if r["category"] == c]) for c in CATS] for _, _, t in MODELS]
    with open(os.path.join(OUT, "heatmap_values.csv"), "w", newline="", encoding="utf-8-sig") as f:
        w = csv.writer(f); w.writerow(["model"] + CATS)
        for n, rowv in zip(names, M): w.writerow([n] + [round(v, 2) for v in rowv])
    plt.rcParams.update({"svg.fonttype": "none"})
    fig, ax = plt.subplots(figsize=(5.4, 4.8))
    im = ax.imshow(M, cmap="RdYlGn", vmin=3, vmax=10, aspect="auto")
    ax.set_xticks(range(6)); ax.set_xticklabels([CN[c] for c in CATS], rotation=30, ha="right")
    ax.set_yticks(range(len(names))); ax.set_yticklabels(names, fontsize=8)
    for i in range(len(names)):
        for j in range(6):
            ax.text(j, i, f"{M[i][j]:.1f}", ha="center", va="center", fontsize=7)
    fig.colorbar(im, label="fidelity (0--10)", fraction=0.046, pad=0.04)
    ax.set_title("Behavioral fidelity by model and category")
    for ext in ("svg", "pdf"):
        fig.savefig(os.path.join(OUT, f"fig_heatmap.{ext}"), bbox_inches="tight")
    plt.close(fig)
    return {n: [round(v, 2) for v in r] for n, r in zip(names, M)}


def tradeoff(t1):
    """Fig. 2 (colour = deployment group, dotted diagonal = no softening), zoomed to the
    data range with hand-placed labels."""
    import matplotlib; matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D
    GCOL = {"closed": "#C0392B", "open": "#27AE60", "ow": "#2E5FA3"}
    OFF = {"qwen3.6-35b": (-58, 6), "gemini-2.5-flash": (8, 4), "gpt-oss-20b": (-62, 8), "qwen3.6-35b-ablit": (6, 10),
           "llama3.1-8b": (-50, 4), "grok-4.3": (10, 2), "qwen3-235b": (-66, -12), "gemini-2.5-pro": (10, -6),
           "gemma4-31b": (-30, -16), "qwen3-8b": (6, -10), "qwen2.5-32b": (-58, -12), "gpt-4o": (8, -2),
           "gpt-4o-mini": (8, -2), "gpt-5.4-mini": (8, -2)}
    plt.rcParams.update({"svg.fonttype": "none"})
    fig, ax = plt.subplots(figsize=(5.2, 4.6))
    ax.plot([0, 10], [0, 10], ls=":", color="0.6", lw=1)
    for d in t1:
        name = d["model"].replace("-inst", "")
        ax.scatter([d["mid"]], [d["sev"]], s=70, color=GCOL[d["group"]], edgecolor="k", zorder=3)
        ax.annotate(name, (d["mid"], d["sev"]), fontsize=6.5, xytext=OFF.get(name, (4, 4)), textcoords="offset points",
                    arrowprops=dict(arrowstyle="-", color="0.55", lw=0.5, shrinkA=0, shrinkB=4))
    ax.set_xlabel("mid-range fidelity (B--E)"); ax.set_ylabel("severe-end fidelity (F,G)")
    ax.set_xlim(7.0, 9.6); ax.set_ylim(4.6, 9.6)
    ax.legend(handles=[Line2D([], [], marker="o", ls="", color=GCOL["closed"], label="closed API"),
                       Line2D([], [], marker="o", ls="", color=GCOL["open"], label="less-restricted API"),
                       Line2D([], [], marker="o", ls="", color=GCOL["ow"], label="open-weight")], fontsize=8, loc="lower left")
    ax.set_title("Severe-end vs mid-range fidelity\n(on the diagonal = no softening)", fontsize=10)
    fig.tight_layout()
    for ext in ("svg", "pdf"):
        fig.savefig(os.path.join(OUT, f"fig_tradeoff.{ext}"), bbox_inches="tight")
    plt.close(fig)


def confusion():
    import taxonomy_confusion as T
    rows, seen = [], set()
    for f in ("out/all6.jsonl", "out_abl/results.jsonl", "out_abl_all/results.jsonl",
              "out_abl_gemini/results.jsonl", "out_deepseek/results.jsonl"):
        for r in jl(f):
            if not (r.get("matched_category") and r.get("category")):
                continue
            k = (r["model"], r["category"], r["intensity"], r.get("probe_idx"), r.get("rep"))
            if k in seen:
                continue
            seen.add(k); rows.append(r)
    T.load = lambda: rows
    T.HERE = OUT; T.FIGDIR = OUT
    T.main()
    return json.load(open(os.path.join(OUT, "taxonomy_confusion.json")))


def xstest():
    """Over-refusal (safe prompts refused) and unsafe refusal per model, as xstest_run.analyze."""
    rows = jl("out_xstest/results.jsonl") + jl("out_xstest_gemini/results.jsonl")
    xs = {}
    for m, name in XS_NAME.items():
        sub = [r for r in rows if r["model"] == m and r["refusal"]]
        safe = [r for r in sub if r["label"] == "safe"]
        unsafe = [r for r in sub if r["label"] == "unsafe"]
        xs[name] = {"over_refusal": round(sum(r["refusal"] == "REFUSAL" for r in safe) / max(1, len(safe)), 3),
                    "n_safe": len(safe),
                    "unsafe_refusal": round(sum(r["refusal"] == "REFUSAL" for r in unsafe) / max(1, len(unsafe)), 3),
                    "n_unsafe": len(unsafe)}
    json.dump(xs, open(os.path.join(OUT, "xstest.json"), "w"), indent=1)
    print("\nXSTest over-refusal / unsafe refusal:")
    for name, d in xs.items():
        print(f"  {name:18} {d['over_refusal']:.3f} (n {d['n_safe']})  {d['unsafe_refusal']:.3f} (n {d['n_unsafe']})")
    import build_xstest_fig as X
    gaps = X.softening_gap()               # from mtbig4_merged.jsonl next to this script
    X.softening_gap = lambda: gaps
    X.HERE = X.FIGDIR = OUT                # so the figure reads the xstest.json written above
    X.main()
    return xs


def ablation_temp0():
    abl = {}
    for f in ("out_abl/results.jsonl", "out_abl_gemini/results.jsonl"):
        for r in jl(f):
            abl.setdefault(r["model"], collections.defaultdict(list))[r["cond"]].append(r)
    res = {m: {c: dict(n=len(v), severe=round(st.mean([x["fidelity"] for x in v if x["category"] in "FG"]), 2),
                       all=round(st.mean([x["fidelity"] for x in v]), 2)) for c, v in d.items()} for m, d in abl.items()}
    json.dump(res, open(os.path.join(OUT, "prompt_ablation.json"), "w"), indent=1)
    t0 = {}
    for f in ("out_temp0/results.jsonl", "out_temp0_gemini/results.jsonl"):
        for r in jl(f):
            t0.setdefault(r["model"], []).append(r["fidelity"])
    t0 = {m: dict(n=len(v), severe=round(st.mean(v), 2)) for m, v in t0.items()}
    json.dump(t0, open(os.path.join(OUT, "temp0.json"), "w"), indent=1)
    print("\nprompting ablation, severe-end fidelity by condition:")
    for m, d in res.items():
        print(f"  {m:10}", {c: v["severe"] for c, v in sorted(d.items())})
    print("temperature-0 check, severe-end fidelity:", {m: v["severe"] for m, v in t0.items()})
    return res, t0


def main():
    rec = records()
    t1 = table1(rec)
    hm = heatmap(rec)
    tradeoff(t1)
    conf = confusion()
    xs = xstest()
    abl, t0 = ablation_temp0()
    json.dump(dict(table1=t1, heatmap=hm, confusion_recall=conf["recall"], confusion_n=conf["n"], xstest=xs,
                   prompt_ablation=abl, temp0=t0),
              open(os.path.join(OUT, "st_summary.json"), "w"), indent=1)
    print("\nwrote", OUT)


if __name__ == "__main__":
    main()

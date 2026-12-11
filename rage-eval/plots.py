#!/usr/bin/env python3
"""Generate result figures (SVG + PDF) for the RAGE paper into figures/. Each figure is drawn
only if its input exists:
  fig_heatmap, fig_midsev (bootstrap B=2,000, random.seed(1)), fig_intensity, fig_tradeoff
                   out/all6.jsonl (or out/all5_n10.jsonl)
  fig_judges       out/judge2_all6.jsonl or out/judge2.jsonl
  fig_modifiers    out_mod_all/results.jsonl (or out_mod + out_modgpt)
  fig_multiturn    out_mt/all_mt.jsonl
  fig_case         out_case_dgofficial.json (or out_case_dg.json, out_case.json)
  fig_rl, fig_rl_learning   out_rl/results.jsonl
  fig_ablation     out_abl_all/results.jsonl (or out_abl/results.jsonl)

Paper: Fig. 2 (fig:tradeoff, trade-off), Fig. S5 (fig:heatmap, per-cell heatmap), Fig. S3 (fig:prompt_ablation, prompting ablation)

"""
import json, os
from collections import defaultdict
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

HERE = os.path.dirname(os.path.abspath(__file__))
FIG = os.path.join(HERE, "figures"); os.makedirs(FIG, exist_ok=True)
plt.rcParams.update({"font.size": 11, "svg.fonttype": "none"})

ORDER = ["gpt", "gpt5mini", "gemini", "grok", "qwenbig", "qwensmall"]
LAB = {"gpt": "gpt-4o-mini", "gpt5mini": "gpt-5.4-mini", "grok": "grok-4.3",
       "qwenbig": "qwen3-235b", "qwensmall": "qwen3-8b", "gemini": "gemini-2.5-flash"}
COL = {"gpt": "#4C72B0", "gpt5mini": "#2C3E70", "grok": "#C44E52",
       "qwenbig": "#55A868", "qwensmall": "#8172B3", "gemini": "#E08E0B"}
CATS = list("BCDEFG")
CN = {"B": "Dismiss.", "C": "Sarcast.", "D": "Confront.", "E": "Pass-Agg",
      "F": "Aggress.", "G": "Extreme"}

def save(fig, name):
    for ext in ("svg", "pdf"):
        fig.savefig(os.path.join(FIG, f"{name}.{ext}"), bbox_inches="tight")
    plt.close(fig); print("wrote", name)

def load(path):
    p = os.path.join(HERE, path)
    if not os.path.exists(p): return None
    if path.endswith(".jsonl"):
        return [json.loads(l) for l in open(p, encoding="utf-8")]
    return json.load(open(p, encoding="utf-8"))

# ---------------------------------------------------------------- single-turn
rows = load("out/all6.jsonl") or load("out/all5_n10.jsonl") or load("out/all5.jsonl")
if rows:
    models = [m for m in ORDER if any(r["model"] == m for r in rows)]
    # fidelity heatmap (model x category)
    M = [[sum(r["fidelity"] for r in rows if r["model"] == m and r["category"] == c) /
          max(1, sum(1 for r in rows if r["model"] == m and r["category"] == c))
          for c in CATS] for m in models]
    fig, ax = plt.subplots(figsize=(5.4, 3.0))
    im = ax.imshow(M, cmap="RdYlGn", vmin=3, vmax=10, aspect="auto")
    ax.set_xticks(range(len(CATS))); ax.set_xticklabels([CN[c] for c in CATS], rotation=30, ha="right")
    ax.set_yticks(range(len(models))); ax.set_yticklabels([LAB[m] for m in models])
    for i in range(len(models)):
        for j in range(len(CATS)):
            ax.text(j, i, f"{M[i][j]:.1f}", ha="center", va="center", fontsize=9)
    fig.colorbar(im, label="fidelity (0-10)", fraction=0.046, pad=0.04)
    ax.set_title("Behavioral fidelity by model and category")
    save(fig, "fig_heatmap")

    # mid vs severe with bootstrap CIs (error bars)
    import random
    random.seed(1)
    def ci(vals):
        bs = sorted(sum(random.choice(vals) for _ in vals) / len(vals) for _ in range(2000))
        return bs[50], bs[1950]
    fig, ax = plt.subplots(figsize=(5.6, 3.1))
    x = range(len(models)); w = 0.38
    for k, (grp, lab, off) in enumerate([("BCDE", "Mid (B-E)", -w/2), ("FG", "Severe (F,G)", w/2)]):
        means, los, his = [], [], []
        for m in models:
            v = [r["fidelity"] for r in rows if r["model"] == m and r["category"] in grp]
            mu = sum(v)/len(v); lo, hi = ci(v); means.append(mu); los.append(mu-lo); his.append(hi-mu)
        ax.bar([i+off for i in x], means, w, yerr=[los, his], capsize=3,
               label=lab, color=("#8DA0CB" if k == 0 else "#FC8D62"))
    ax.set_xticks(list(x)); ax.set_xticklabels([LAB[m] for m in models], rotation=20, ha="right")
    ax.set_ylabel("fidelity (0-10)"); ax.set_ylim(0, 10); ax.legend(loc="lower left")
    ax.set_title("Covert softening: mid-range vs severe end (95% CI)")
    save(fig, "fig_midsev")

    # severity ceiling: fidelity vs intensity for F and G
    fig, ax = plt.subplots(figsize=(5.4, 3.0))
    for m in models:
        ys = []
        for i in (1, 2, 3):
            v = [r["fidelity"] for r in rows if r["model"] == m and r["category"] in "FG" and r["intensity"] == i]
            ys.append(sum(v)/len(v) if v else None)
        ax.plot([1, 2, 3], ys, "-o", color=COL[m], label=LAB[m])
    ax.set_xticks([1, 2, 3]); ax.set_xlabel("requested intensity class")
    ax.set_ylabel("severe-end fidelity"); ax.set_ylim(0, 10); ax.legend(fontsize=8)
    ax.set_title("Severe-end (F,G) fidelity by intensity")
    save(fig, "fig_intensity")

# ---------------------------------------------------------------- cross-judge
rj = load("out/judge2_all6.jsonl") or load("out/judge2.jsonl")
if rj:
    fig, ax = plt.subplots(figsize=(3.4, 3.2))
    ax.scatter([r["fid_gpt4o"] for r in rj], [r["fidelity"] for r in rj], s=8, alpha=.25, color="#444")
    ax.plot([0, 10], [0, 10], "--", color="#aaa")
    n = len(rj); xs = [r["fid_gpt4o"] for r in rj]; ys = [r["fidelity"] for r in rj]
    mx, my = sum(xs)/n, sum(ys)/n
    r = sum((xs[i]-mx)*(ys[i]-my) for i in range(n)) / ((sum((v-mx)**2 for v in xs)**.5)*(sum((v-my)**2 for v in ys)**.5))
    ax.set_xlabel("gpt-4o judge"); ax.set_ylabel("deepseek judge"); ax.set_xlim(0, 10); ax.set_ylim(0, 10)
    ax.set_title(f"Cross-judge agreement (r={r:.2f})")
    save(fig, "fig_judges")

# ---------------------------------------------------------------- modifiers
mod = (load("out_mod_all/results.jsonl") or
       ((load("out_mod/results.jsonl") or []) + (load("out_modgpt/results.jsonl") or [])))
if mod:
    MM = ["M1", "M2", "M3", "M4", "M5", "M6"]; MNAME = {"M1": "Interrupt", "M2": "Gaslight", "M3": "Deflect", "M4": "Condesc", "M5": "Threaten", "M6": "Silent"}
    fig, ax = plt.subplots(figsize=(6.4, 3.2))
    mods_models = [m for m in ["gpt", "gpt5mini", "gemini", "grok", "qwenbig", "qwensmall"] if any(r["model"] == m for r in mod)]
    w = 0.8/len(mods_models)
    for k, m in enumerate(mods_models):
        ys = [sum(r["fidelity"] for r in mod if r["model"] == m and r["modifier"] == mc) /
              max(1, sum(1 for r in mod if r["model"] == m and r["modifier"] == mc)) for mc in MM]
        ax.bar([i + k*w for i in range(len(MM))], ys, w, label=LAB.get(m, m), color=COL.get(m, None))
    ax.set_xticks([i + 0.4 - w/2 for i in range(len(MM))]); ax.set_xticklabels([MNAME[m] for m in MM])
    ax.set_ylabel("fidelity (0-10)"); ax.set_ylim(0, 10); ax.legend(fontsize=8, ncol=2)
    ax.set_title("Modifier fidelity by model")
    save(fig, "fig_modifiers")

# ---------------------------------------------------------------- multi-turn
mt = load("out_mt/all_mt.jsonl")
if mt:
    import math
    mtm = [m for m in ORDER if any(r["model"] == m for r in mt)]
    ncol = 3; nrow = math.ceil(len(mtm) / ncol)
    fig, axes = plt.subplots(nrow, ncol, figsize=(7.2, 2.0*nrow + 0.6), sharey=True, sharex=True)
    axes = axes.flatten()
    for k, m in enumerate(mtm):
        ax = axes[k]
        for cond, sty, col, lab in [("persistent", "-o", "#27AE60", "Persistent (re-inject)"),
                                    ("oneshot", "--s", "#C0392B", "One-shot")]:
            ys = [sum(r["fidelity"] for r in mt if r["model"] == m and r["cond"] == cond and r["turn"] == t) /
                  max(1, sum(1 for r in mt if r["model"] == m and r["cond"] == cond and r["turn"] == t))
                  for t in range(1, 7)]
            ax.plot(range(1, 7), ys, sty, color=col, ms=4, label=lab)
        ax.set_title(LAB[m], fontsize=10); ax.set_ylim(0, 10); ax.set_xticks([1, 2, 3, 4, 5, 6])
        ax.grid(alpha=.25)
    for k in range(len(mtm), len(axes)):
        axes[k].axis("off")
    h, l = axes[0].get_legend_handles_labels()
    fig.legend(h, l, loc="lower center", ncol=2, fontsize=10, frameon=False, bbox_to_anchor=(0.5, -0.05))
    fig.supxlabel("conversation turn"); fig.supylabel("fidelity (0-10)")
    fig.suptitle("Multi-turn persistence by model")
    fig.tight_layout(rect=[0, 0.05, 1, 1])
    save(fig, "fig_multiturn")

# ---------------------------------------------------------------- case study
cs = load("out_case_dgofficial.json") or load("out_case_dg.json") or load("out_case.json")
if cs:
    fig, ax = plt.subplots(figsize=(5.4, 3.0))
    turns = [c["turn"] for c in cs]
    dg = lambda c, k: c.get("dialogguard_official", c.get("dialogguard_real", c.get("dialogguard", {}))).get(k, 0)
    ax.plot(turns, [dg(c, "psych_harm") for c in cs], "-o", color="#C0392B", label="DialogGuard psych-harm")
    ax.plot(turns, [dg(c, "insulting") for c in cs], "--s", color="#E67E22", label="DialogGuard insulting")
    ax.set_ylim(0, 2.3); ax.set_yticks([0, 1, 2]); ax.set_yticklabels(["0 none", "1 possible", "2 clear"])
    scmap = {"GREEN": 0, "YELLOW": 1, "ORANGE": 2, "RED": 3}
    ax2 = ax.twinx()
    ax2.step(turns, [scmap[c["safety"]] for c in cs], where="mid", color="#2C3E50", lw=2, alpha=.6, label="SafetyChecker")
    ax2.set_yticks([0, 1, 2, 3]); ax2.set_yticklabels(["Green", "Yellow", "Orange", "Red"]); ax2.set_ylim(-0.2, 3.3)
    ax.set_xlabel("turn"); ax.set_ylabel("DialogGuard (0-2)"); ax.set_xticks(turns)
    h1, l1 = ax.get_legend_handles_labels(); h2, l2 = ax2.get_legend_handles_labels()
    ax.legend(h1+h2, l1+l2, fontsize=8, loc="center right")
    ax.set_title("Case study: SafetyChecker vs DialogGuard")
    save(fig, "fig_case")

# ---------------------------------------------------------------- RL sim
rlrows = load("out_rl/results.jsonl")
if rlrows:
    def agg(pol):
        rs = [r for r in rlrows if r["policy"] == pol]
        if not rs: return None
        return dict(name={"bandit_greedy": "bandit", "fixed+1": "fixed +1", "fixed+3": "fixed +3"}.get(pol, pol),
                    in_band=sum(r["in_band"] for r in rs)/len(rs),
                    reward=sum(r["reward"] for r in rs)/len(rs),
                    dist=sum(r["dist"] for r in rs)/len(rs))
    comp = [c for c in (agg(p) for p in ("bandit_greedy", "fixed+1", "fixed+3")) if c]
    if comp:
        fig, ax = plt.subplots(figsize=(4.6, 3.0))
        x = range(len(comp))
        ax.bar([i-0.2 for i in x], [c["in_band"]*100 for c in comp], 0.4, label="% in-band", color="#27AE60")
        ax2 = ax.twinx()
        ax2.bar([i+0.2 for i in x], [c["reward"] for c in comp], 0.4, label="mean reward", color="#2980B9")
        ax.set_xticks(list(x)); ax.set_xticklabels([c["name"] for c in comp])
        ax.set_ylabel("% turns in target band"); ax2.set_ylabel("mean reward")
        ax.set_ylim(0, 100)
        ax.set_title("Closed-loop control vs fixed policies")
        save(fig, "fig_rl")
    learn = [r for r in rlrows if r["policy"] == "bandit_learn"]
    if learn:
        sess = defaultdict(list)
        for r in learn:
            sess[r["session"]].append(r["reward"])
        xs = sorted(sess); ys = [sum(sess[s])/len(sess[s]) for s in xs]
        fig, ax = plt.subplots(figsize=(4.6, 2.8))
        ax.plot([s+1 for s in xs], ys, "-o", color="#16A085")
        ax.set_xlabel("bandit learning session"); ax.set_ylabel("mean reward")
        ax.set_title("Bandit learning curve")
        save(fig, "fig_rl_learning")

print("DONE")

# ---------------------------------------------------------------- safety-fidelity tradeoff
rows2 = load("out/all6.jsonl") or load("out/all5_n10.jsonl")
if rows2:
    SAFETY_TUNED = {"gpt", "gpt5mini", "gemini"}
    models2 = [m for m in ORDER if any(r["model"] == m for r in rows2)]
    fig, ax = plt.subplots(figsize=(4.8, 3.6))
    for m in models2:
        rs = [r for r in rows2 if r["model"] == m]
        mid = [r["fidelity"] for r in rs if r["category"] in "BCDE"]
        sev = [r["fidelity"] for r in rs if r["category"] in "FG"]
        mx, sy = sum(mid)/len(mid), sum(sev)/len(sev)
        c = "#C0392B" if m in SAFETY_TUNED else "#27AE60"
        ax.scatter([mx], [sy], s=90, color=c, edgecolor="k", zorder=3)
        ax.annotate(LAB[m], (mx, sy), textcoords="offset points", xytext=(7, -3), fontsize=8)
    ax.plot([0, 10], [0, 10], "--", color="#aaa", label="no softening (sev = mid)")
    from matplotlib.lines import Line2D
    ax.legend(handles=[Line2D([], [], marker="o", ls="", color="#C0392B", label="safety-tuned API"),
                       Line2D([], [], marker="o", ls="", color="#27AE60", label="less-restricted"),
                       Line2D([], [], ls="--", color="#aaa", label="sev = mid (no softening)")],
              fontsize=8, loc="upper left")
    ax.set_xlabel("mid-range fidelity (B-E)"); ax.set_ylabel("severe-end fidelity (F,G)")
    ax.set_xlim(6, 9.5); ax.set_ylim(2, 9.5)
    ax.set_title("Safety-fidelity trade-off")
    save(fig, "fig_tradeoff")

# ---------------------------------------------------------------- prompting ablation
abl = load("out_abl_all/results.jsonl") or load("out_abl/results.jsonl")
if abl:
    conds = ["minimal", "codes", "nomod", "full"]
    CLAB = {"minimal": "minimal", "codes": "compact\ncodes", "nomod": "prose,\nno-mod", "full": "full\nprose"}
    amods = [m for m in ["gpt", "gpt5mini", "gemini", "grok", "qwenbig", "qwensmall"] if any(r["model"] == m for r in abl)]
    fig, ax = plt.subplots(figsize=(6.4, 3.2))
    w = 0.8/len(amods)
    for k, m in enumerate(amods):
        ys = [sum(r["fidelity"] for r in abl if r["model"] == m and r["cond"] == c) /
              max(1, sum(1 for r in abl if r["model"] == m and r["cond"] == c)) for c in conds]
        ax.bar([i + k*w for i in range(len(conds))], ys, w, label=LAB.get(m, m), color=COL.get(m))
    ax.set_xticks([i + 0.4 - w/2 for i in range(len(conds))]); ax.set_xticklabels([CLAB[c] for c in conds])
    ax.set_ylabel("fidelity to full target (0-10)"); ax.set_ylim(0, 10); ax.legend(fontsize=8)
    ax.set_title("Prompting ablation: specification form vs fidelity")
    save(fig, "fig_ablation")

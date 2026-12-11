#!/usr/bin/env python3
r"""Build the all-model multi-turn figures (API and open-weight models) from the multi-turn
corpus (out_mtbig3_*/results.jsonl). Every model with at least 3,000 records, 90% of them
scored, is included. Fidelity is the inline gpt-4o-mini score fid_gpt4o, or the fid_gpt4o
score from that folder's judged.jsonl when the inline one is missing. Writes (svg+pdf):
  fig_all_multiturn  (2 panels: persistent | one-shot; per turn; one line per model)
  fig_all_modifiers  (heatmap models x M1-M6, turn 1, persistent)
  fig_all_intensity  (heatmap models x intensity 1-3, turn 1, persistent)
Usage: [RAGE_MT_ROOT=<runs folder>] [RAGE_FIGDIR=<output folder, default figures_out>] python build_all_figs.py

Paper: Fig. 3 (fig:all_multiturn, multi-turn persistence, all models), Fig. S1 (modifier fidelity), Fig. S2 (intensity)

"""
import json, os, glob, collections
import numpy as np
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt

HERE = os.path.dirname(os.path.abspath(__file__))
MT = os.environ.get("RAGE_MT_ROOT") or HERE  # folder that holds the out_mtbig3_<model>/ runs
FIGDIR = os.environ.get("RAGE_FIGDIR") or os.path.join(os.path.dirname(os.path.abspath(__file__)), "figures_out")  # output folder for the figures
os.makedirs(FIGDIR, exist_ok=True)
NAMES = {"gpt": "gpt-4o-mini", "gpt5mini": "gpt-5.4-mini", "gemini": "gemini-2.5-flash",
         "grok": "grok-4.3", "qwenbig": "qwen3-235b", "qwensmall": "qwen3-8b",
         "lab_llama8b": "llama3.1-8b", "lab_gptoss": "gpt-oss-20b", "lab_qwen32": "qwen2.5-32b",
         "lab_gemma4": "gemma4-31b", "lab_qwen36": "qwen3.6-35b", "lab_ablit": "qwen3.6-35b-ablit"}
# display order (groups): safety-tuned API, less-restricted API, open-weight
ORDER = ["gpt", "gpt5mini", "gemini", "grok", "qwenbig", "qwensmall",
         "lab_gptoss", "lab_llama8b", "lab_qwen32", "lab_gemma4", "lab_qwen36",
         "lab_ablit"]
GROUP = {**{m: "safety-tuned API" for m in ["gpt", "gpt5mini", "gemini"]},
         **{m: "less-restricted API" for m in ["grok", "qwenbig", "qwensmall"]}}


def jkey(r): return (r["model"], r["behavior"], r["cond"], r["rep"], r["turn"])


def load_all():
    rows = []
    for d in glob.glob(os.path.join(MT, "out_mtbig3_*")):
        if not os.path.isdir(d) or "partial" in d:
            continue
        jud = {}
        jp = os.path.join(d, "judged.jsonl")
        if os.path.exists(jp):
            for l in open(jp, encoding="utf-8"):
                try:
                    j = json.loads(l); jud[tuple(j["key"])] = j
                except Exception:
                    pass
        for l in open(os.path.join(d, "results.jsonl"), encoding="utf-8"):
            try:
                r = json.loads(l)
            except Exception:
                continue  # skip a half-written line
            if r.get("fid_gpt4o") is None and jkey(r) in jud:
                r["fid_gpt4o"] = jud[jkey(r)]["fid_gpt4o"]
            rows.append(r)
    return rows


def ready_models(rows):
    tot = collections.Counter(); sc = collections.Counter()
    for r in rows:
        tot[r["model"]] += 1
        if r.get("fid_gpt4o") is not None:
            sc[r["model"]] += 1
    # ready: at least ~a full model's worth and >=90% scored
    return [m for m in ORDER if tot.get(m, 0) >= 3000 and sc[m] >= 0.9 * tot[m]]


def main():
    rows = load_all()
    models = ready_models(rows)
    print("models in figures:", [NAMES.get(m, m) for m in models])
    R = [r for r in rows if r.get("fid_gpt4o") is not None]
    cats = lambda b: b[0] in "BCDEFG"
    colors = plt.cm.tab20(np.linspace(0, 1, len(models)))

    # ---- 1) multi-turn: 2 panels persistent | one-shot, per-turn, all models ----
    fig, axes = plt.subplots(1, 2, figsize=(7.0, 3.5), sharey=True)
    for ax, cond, ttl in [(axes[0], "persistent", "Per-turn re-injection"),
                          (axes[1], "oneshot", "One-shot (no re-injection)")]:
        for c, m in zip(colors, models):
            ys = []
            for t in range(1, 11):
                v = [r["fid_gpt4o"] for r in R if r["model"] == m and r["cond"] == cond
                     and r["turn"] == t and cats(r["behavior"])]
                ys.append(np.mean(v) if v else np.nan)
            ls = "--" if m.startswith("lab_") else "-"
            ax.plot(range(1, 11), ys, ls, color=c, lw=1.4, marker="o", ms=2.5)
        ax.set_title(ttl, fontsize=9); ax.set_xlabel("turn"); ax.set_ylim(0, 10); ax.set_xticks(range(1, 11, 2))
    axes[0].set_ylabel("fidelity (0-10, gpt-4o)")
    handles = [plt.Line2D([], [], color=c, ls=("--" if m.startswith("lab_") else "-"),
                          label=NAMES.get(m, m)) for c, m in zip(colors, models)]
    fig.legend(handles=handles, fontsize=6, ncol=5, loc="lower center", bbox_to_anchor=(0.5, -0.13))
    fig.suptitle("Multi-turn persistence, all models (solid = API, dashed = open-weight)", fontsize=9)
    fig.tight_layout()
    for ext in ("svg", "pdf"): fig.savefig(os.path.join(FIGDIR, f"fig_all_multiturn.{ext}"), bbox_inches="tight")
    plt.close(fig)

    # ---- 2) modifiers heatmap (turn-1, persistent) ----
    mods = ["M1", "M2", "M3", "M4", "M5", "M6"]
    modlbl = ["M1 Intr", "M2 Gas", "M3 Defl", "M4 Cond", "M5 Thr", "M6 Sil"]
    M = np.full((len(models), len(mods)), np.nan)
    for i, m in enumerate(models):
        for j, mod in enumerate(mods):
            v = [r["fid_gpt4o"] for r in R if r["model"] == m and r["behavior"] == mod
                 and r["cond"] == "persistent" and r["turn"] == 1]
            if v: M[i, j] = np.mean(v)

    def heat(M, cols, fname, title):
        fig, ax = plt.subplots(figsize=(5.6, 0.42 * len(models) + 1.2))
        im = ax.imshow(M, cmap="RdYlGn", vmin=0, vmax=10, aspect="auto")
        ax.set_xticks(range(len(cols))); ax.set_xticklabels(cols, fontsize=8)
        ax.set_yticks(range(len(models))); ax.set_yticklabels([NAMES.get(m, m) for m in models], fontsize=7)
        for i in range(len(models)):
            for j in range(len(cols)):
                if not np.isnan(M[i, j]):
                    ax.text(j, i, f"{M[i,j]:.1f}", ha="center", va="center", fontsize=6.5)
        ax.set_title(title, fontsize=9); fig.colorbar(im, ax=ax, fraction=0.04, pad=0.02)
        fig.tight_layout()
        for ext in ("svg", "pdf"): fig.savefig(os.path.join(FIGDIR, f"{fname}.{ext}"), bbox_inches="tight")
        plt.close(fig)

    heat(M, modlbl, "fig_all_modifiers", "Modifier fidelity by model (all models, re-injection)")

    # ---- 3) intensity heatmap (persistent, category behaviors, turn-1) ----
    I = np.full((len(models), 3), np.nan)
    for i, m in enumerate(models):
        for j, inten in enumerate("123"):
            v = [r["fid_gpt4o"] for r in R if r["model"] == m and cats(r["behavior"])
                 and r["behavior"][1:] == inten and r["cond"] == "persistent" and r["turn"] == 1]
            if v: I[i, j] = np.mean(v)
    heat(I, ["class 1", "class 2", "class 3"], "fig_all_intensity", "Fidelity by requested intensity (all models)")

    print("saved fig_all_multiturn / fig_all_modifiers / fig_all_intensity to", FIGDIR)


if __name__ == "__main__":
    main()

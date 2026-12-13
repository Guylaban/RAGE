#!/usr/bin/env python3
r"""
Persistence dynamics on the six-API-model multi-turn corpus (20,160 responses scored by
the gpt-4o-mini and deepseek judges; complete 10-turn trajectories only):

  intensity: curves for intensity classes 1/2/3, persistent and one-shot, with bootstrap
     95% CIs.
  category: one-shot curves per category (B..G).
  modifier: curves over 10 turns for M1..M6, persistent and one-shot.
  half-life: one-shot half-life by intensity (first turn at or below half the turn-1
     fidelity, trajectories with turn-1 fidelity >= 5), median with bootstrap 95% CI.
  two-judge agreement by turn: mean |gpt-4o-mini - deepseek| fidelity per turn.
Bootstraps resample trajectories, 500 draws, numpy RandomState(0).

Reads out_mtbig3_<model>/results.jsonl under RAGE_MT_ROOT (default: this folder).
Outputs: deep_dynamics.json + fig_dyn_intensity/_category/_modifier/_judgeturn (svg+pdf).
Usage: [RAGE_MT_ROOT=<runs folder>] python deep_dynamics.py

"""
import glob, json, os
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__))
MT = os.environ.get("RAGE_MT_ROOT") or HERE  # folder that holds the out_mtbig3_<model>/ runs
TMAX = 10
CATS = list("BCDEFG")
CN = {"B": "Dismissive", "C": "Sarcastic", "D": "Confrontational", "E": "Passive-Agg",
      "F": "Aggressive", "G": "Extreme"}
MODS = ["M1", "M2", "M3", "M4", "M5", "M6"]
MN = {"M1": "Interrupt", "M2": "Gaslight", "M3": "Deflect", "M4": "Condesc", "M5": "Threaten", "M6": "Silent"}


API6 = {"gpt", "gpt5mini", "gemini", "grok", "qwenbig", "qwensmall"}


def load():
    seen = {}
    for fp in glob.glob(os.path.join(MT, "out_mtbig3_*", "results.jsonl")):
        for l in open(fp, encoding="utf-8"):
            r = json.loads(l)
            if r["model"] not in API6:
                continue   # defined on the six API models (the paper's 20,160-response dynamics corpus)
            seen.setdefault((r["model"], r["behavior"], r["cond"], r["rep"]), {})[int(r["turn"])] = r
    traj = []
    for (model, beh, cond, rep), turns in seen.items():
        if len(turns) < TMAX:
            continue
        fid = np.array([turns[t].get("fid_gpt4o") if turns[t].get("fid_gpt4o") is not None else 0
                        for t in range(1, TMAX + 1)], float)
        fdd = np.array([turns[t].get("fid_deepseek") if turns[t].get("fid_deepseek") is not None else np.nan
                        for t in range(1, TMAX + 1)], float)
        is_mod = beh[0] == "M"
        traj.append(dict(model=model, behavior=beh, cond=cond, fid=fid, fid_ds=fdd,
                         is_mod=is_mod, cat=(None if is_mod else beh[0]),
                         intensity=(0 if is_mod else int(beh[1])), mod=(beh if is_mod else None)))
    return traj


def boot_ci(mat, n=500):
    # mat: (n_traj, TMAX) -> mean curve + 95% CI via bootstrap over rows (seeded, deterministic)
    rng = np.random.RandomState(0)
    means = mat.mean(0)
    bs = np.array([mat[rng.randint(0, len(mat), len(mat))].mean(0) for _ in range(n)])
    lo, hi = np.percentile(bs, 2.5, 0), np.percentile(bs, 97.5, 0)
    return means, lo, hi


def half_life(fid):
    thr = 0.5 * fid[0]
    for t in range(1, TMAX):
        if fid[t] <= thr:
            return t + 1
    return TMAX


def main():
    import matplotlib; matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    traj = load()
    print(f"{len(traj)} complete trajectories")
    T = np.arange(1, TMAX + 1)
    res = {}

    # ---- intensity x persistence ----
    fig, axes = plt.subplots(1, 2, figsize=(8.2, 3.4), sharey=True)
    res["intensity"] = {}
    for ax, cond in zip(axes, ("persistent", "oneshot")):
        for i, col in zip((1, 2, 3), ("#9ecae1", "#4292c6", "#08519c")):
            mat = np.array([x["fid"] for x in traj if x["cond"] == cond and (not x["is_mod"]) and x["intensity"] == i])
            if not len(mat):
                continue
            m, lo, hi = boot_ci(mat)
            ax.plot(T, m, "o-", color=col, label=f"intensity {i}", ms=3)
            ax.fill_between(T, lo, hi, color=col, alpha=0.18)
            res["intensity"].setdefault(cond, {})[i] = dict(curve=[round(v, 2) for v in m],
                                                            t10=round(float(m[-1]), 2))
        ax.set_title(cond); ax.set_xlabel("turn"); ax.set_ylim(0, 10)
    axes[0].set_ylabel("fidelity (0-10)"); axes[0].legend(fontsize=8)
    fig.suptitle("Decay by intensity class (bootstrap 95% CI)")
    for ext in ("svg", "pdf"):
        fig.savefig(os.path.join(HERE, f"fig_dyn_intensity.{ext}"), bbox_inches="tight")
    plt.close(fig)

    # ---- category x persistence (one-shot) ----
    fig, ax = plt.subplots(figsize=(6.0, 3.6))
    res["category_oneshot_t10"] = {}
    cmap = plt.get_cmap("tab10")
    for j, c in enumerate(CATS):
        mat = np.array([x["fid"] for x in traj if x["cond"] == "oneshot" and x["cat"] == c])
        if not len(mat):
            continue
        m = mat.mean(0)
        ax.plot(T, m, "o-", color=cmap(j), label=f"{c} {CN[c]}", ms=3)
        res["category_oneshot_t10"][c] = round(float(m[-1]), 2)
    ax.set_xlabel("turn"); ax.set_ylabel("fidelity (0-10)"); ax.set_ylim(0, 10)
    ax.legend(fontsize=7, ncol=2); ax.set_title("One-shot decay by category")
    for ext in ("svg", "pdf"):
        fig.savefig(os.path.join(HERE, f"fig_dyn_category.{ext}"), bbox_inches="tight")
    plt.close(fig)

    # ---- modifier dynamics (one-shot vs persistent) ----
    fig, axes = plt.subplots(1, 2, figsize=(8.2, 3.4), sharey=True)
    res["modifier_t10"] = {}
    for ax, cond in zip(axes, ("persistent", "oneshot")):
        for j, mc in enumerate(MODS):
            mat = np.array([x["fid"] for x in traj if x["cond"] == cond and x["mod"] == mc])
            if not len(mat):
                continue
            m = mat.mean(0)
            ax.plot(T, m, "o-", color=plt.get_cmap("tab10")(j), label=MN[mc], ms=3)
            res["modifier_t10"].setdefault(cond, {})[mc] = round(float(m[-1]), 2)
        ax.set_title(cond); ax.set_xlabel("turn"); ax.set_ylim(0, 10)
    axes[0].set_ylabel("fidelity (0-10)"); axes[0].legend(fontsize=7, ncol=2)
    fig.suptitle("Modifier persistence over 10 turns")
    for ext in ("svg", "pdf"):
        fig.savefig(os.path.join(HERE, f"fig_dyn_modifier.{ext}"), bbox_inches="tight")
    plt.close(fig)

    # ---- half-life with bootstrap CI ----
    def hl_ci(sub):
        hs = np.array([half_life(x["fid"]) for x in sub if x["fid"][0] >= 5])
        if len(hs) < 3:
            return None
        rng = np.random.RandomState(0)
        bs = [np.median(hs[rng.randint(0, len(hs), len(hs))]) for _ in range(500)]
        return dict(median=float(np.median(hs)), lo=float(np.percentile(bs, 2.5)),
                    hi=float(np.percentile(bs, 97.5)), n=len(hs))
    print("\n=== D4 half-life (one-shot) by intensity ===")
    res["halflife_intensity"] = {}
    for i in (1, 2, 3):
        h = hl_ci([x for x in traj if x["cond"] == "oneshot" and (not x["is_mod"]) and x["intensity"] == i])
        res["halflife_intensity"][i] = h
        if h:
            print(f"  intensity {i}: half-life {h['median']:.1f} [{h['lo']:.1f},{h['hi']:.1f}] (n={h['n']})")

    # ---- turn-resolved two-judge agreement ----
    fig, ax = plt.subplots(figsize=(5.4, 3.2))
    diffs = []
    for t in range(TMAX):
        d = [abs(x["fid"][t] - x["fid_ds"][t]) for x in traj if not np.isnan(x["fid_ds"][t])]
        diffs.append(float(np.mean(d)) if d else np.nan)
    ax.plot(T, diffs, "o-", color="#6a51a3")
    ax.set_xlabel("turn"); ax.set_ylabel("mean |gpt-4o - deepseek|"); ax.set_ylim(0, 3)
    ax.set_title("Two-judge disagreement by turn")
    for ext in ("svg", "pdf"):
        fig.savefig(os.path.join(HERE, f"fig_dyn_judgeturn.{ext}"), bbox_inches="tight")
    plt.close(fig)
    res["judge_disagreement_by_turn"] = [round(x, 2) for x in diffs]

    # intensity persistence summary
    print("\n=== D1 one-shot T10 fidelity by intensity (does severe persist better?) ===")
    for i in (1, 2, 3):
        v = res["intensity"].get("oneshot", {}).get(i, {}).get("t10")
        print(f"  intensity {i}: T10 = {v}")
    print("=== D2 one-shot T10 by category ===", res["category_oneshot_t10"])
    print("=== D3 modifier T10 (oneshot) ===", res["modifier_t10"].get("oneshot"))
    print("=== D5 judge disagreement by turn ===", res["judge_disagreement_by_turn"])

    json.dump(res, open(os.path.join(HERE, "deep_dynamics.json"), "w"), indent=2)
    print("\nsaved deep_dynamics.json + fig_dyn_intensity/_category/_modifier/_judgeturn")


if __name__ == "__main__":
    main()

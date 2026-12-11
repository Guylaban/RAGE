#!/usr/bin/env python3
r"""
Decay-model robustness: fit quality, tau uncertainty, and whether simpler models explain
the one-shot collapse equally well.
For the 6 API models' one-shot trajectories (categories B-G, gpt-4o-mini fidelity
fid_gpt4o) we fit three nested models to the per-turn fidelity and compare them on all
(trajectory, turn) points:
  constant     f(t)=c                                            (1 param, null)
  linear       f(t)=a+b t                                        (2 params)
  exponential  f(t)=base+(f1-base)e^{-(t-1)/tau}, f1 fixed to turn-1 mean (2 free)
Reports R^2, RMSE, and AIC for each, pooled and per model, plus a bootstrap 95% CI on tau
(300 resamples of whole trajectories, seed 0).
Reads out_mtbig3_<model>/results.jsonl under RAGE_MT_ROOT (default: this folder).
Writes decay_fit.json.
Usage: RAGE_MT_ROOT=<dir> python decay_fit.py

Paper: Table 3 (tau column); Appendix E (fit quality, tau uncertainty, nested model selection)
"""
import json, os, glob
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
MT = os.environ.get("RAGE_MT_ROOT") or HERE  # folder that holds the out_mtbig3_<model>/ runs
TMAX = 10
API = ["gpt", "gpt5mini", "gemini", "grok", "qwenbig", "qwensmall"]
NAME = {"gpt": "gpt-4o-mini", "gpt5mini": "gpt-5.4-mini", "gemini": "gemini-2.5-flash",
        "grok": "grok-4.3", "qwenbig": "qwen3-235b", "qwensmall": "qwen3-8b"}


def load_oneshot():
    """dict[model] -> list of trajectories (each np.array len 10) for one-shot, category cells."""
    out = {}
    for d in glob.glob(os.path.join(MT, "out_mtbig3_*")):
        tag = os.path.basename(d).replace("out_mtbig3_", "")
        if tag not in API:
            continue
        seen = {}
        for l in open(os.path.join(d, "results.jsonl"), encoding="utf-8"):
            try:
                r = json.loads(l)
            except Exception:
                continue
            if r["cond"] != "oneshot" or r.get("fid_gpt4o") is None:
                continue
            if r["behavior"][0] not in "BCDEFG":
                continue
            seen.setdefault((r["behavior"], r["rep"]), {})[int(r["turn"])] = r["fid_gpt4o"]
        traj = [np.array([v[t] for t in range(1, TMAX + 1)], float)
                for v in seen.values() if all(t in v for t in range(1, TMAX + 1))]
        if traj:
            out[tag] = traj
    return out


def fit_three(trajs):
    T = np.arange(1, TMAX + 1)
    Y = np.vstack(trajs)              # (n_traj, 10)
    n = Y.size
    tt = np.tile(T, len(trajs)).astype(float)
    yy = Y.ravel()
    mean_curve = Y.mean(0)
    f1 = mean_curve[0]

    def stats(pred_curve, k):
        pred = np.tile(pred_curve, len(trajs))
        rss = float(np.sum((yy - pred) ** 2))
        tss = float(np.sum((yy - yy.mean()) ** 2))
        r2 = 1 - rss / tss
        rmse = (rss / n) ** 0.5
        aic = n * np.log(rss / n) + 2 * k
        return dict(r2=r2, rmse=rmse, aic=aic)

    # constant
    const = stats(np.full(TMAX, yy.mean()), 1)
    # linear (LS on points); polyfit returns [slope, intercept]
    slope, intercept = np.polyfit(tt, yy, 1)
    lin = stats(intercept + slope * T, 2)
    # exponential: grid fit base,tau (f1 fixed)
    best = (np.inf, 1.0, mean_curve[-1])
    for tau in np.linspace(0.3, 30, 300):
        for base in np.linspace(0, max(f1, 1), 60):
            pred = base + (f1 - base) * np.exp(-(T - 1) / tau)
            e = np.sum((mean_curve - pred) ** 2)
            if e < best[0]:
                best = (e, tau, base)
    tau, base = best[1], best[2]
    expo = stats(base + (f1 - base) * np.exp(-(T - 1) / tau), 2)
    expo["tau"] = float(tau); expo["base"] = float(base); expo["f1"] = float(f1)
    expo["f10"] = float(mean_curve[-1])

    # bootstrap tau CI (resample trajectories)
    taus = []
    rng = np.random.RandomState(0)
    for _ in range(300):
        idx = rng.randint(0, len(trajs), len(trajs))
        mc = Y[idx].mean(0); f1b = mc[0]
        bb = (np.inf, 1.0)
        for tg in np.linspace(0.3, 30, 200):
            for ba in np.linspace(0, max(f1b, 1), 40):
                pr = ba + (f1b - ba) * np.exp(-(T - 1) / tg)
                e = np.sum((mc - pr) ** 2)
                if e < bb[0]:
                    bb = (e, tg)
        taus.append(bb[1])
    expo["tau_ci"] = [float(np.percentile(taus, 2.5)), float(np.percentile(taus, 97.5))]
    return {"n_traj": len(trajs), "constant": const, "linear": lin, "exponential": expo}


def main():
    data = load_oneshot()
    allt = [t for ts in data.values() for t in ts]
    res = {"pooled": fit_three(allt)}
    print(f"pooled one-shot: {len(allt)} trajectories")
    for m in API:
        if m in data:
            res[NAME[m]] = fit_three(data[m])
    json.dump(res, open(os.path.join(HERE, "decay_fit.json"), "w"), indent=2)

    def line(label, d):
        e = d["exponential"]
        print(f"  {label:16} expR2={e['r2']:.3f} linR2={d['linear']['r2']:.3f} constR2={d['constant']['r2']:.3f} | "
              f"AIC exp/lin/const={e['aic']:.0f}/{d['linear']['aic']:.0f}/{d['constant']['aic']:.0f} | "
              f"tau={e['tau']:.1f} CI[{e['tau_ci'][0]:.1f},{e['tau_ci'][1]:.1f}] f1->f10 {e['f1']:.1f}->{e['f10']:.1f}")
    print("\n=== decay model comparison (one-shot) ===")
    line("POOLED", res["pooled"])
    for m in API:
        if NAME[m] in res:
            line(NAME[m], res[NAME[m]])
    print("\nsaved decay_fit.json")


if __name__ == "__main__":
    main()

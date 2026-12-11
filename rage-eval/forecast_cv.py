#!/usr/bin/env python3
r"""
Cross-validation and baselines for the turn-10 collapse forecaster of persona_dynamics.py,
which predicts collapse from the conditioning and turns 1-3.

Input: results.jsonl of the six API-model runs out_mtbig3_<model>/ (gpt, gpt5mini, gemini,
grok, qwenbig, qwensmall) under rage-eval/ or the folder in RAGE_MT_ROOT; only trajectories
with all 10 turns scored. A trajectory counts as collapsed when its mean fidelity over turns
8-10 is below 4.
Outputs: forecast_cv.json, fig_forecast_cv.{svg,pdf}.

Predictors (held-out ROC-AUC; majority-class accuracy is reported as the base rate):
  cond_only     logistic regression on persistent vs one-shot
  static_only   logistic regression on identity (model, condition, behavior), no trajectory
  early_only    logistic regression on turn 1-3 fidelity only
  full_logistic logistic regression on identity + turns 1-3
  gru           GRU forecaster on turns 1-3 + static features (hidden 16, 300 epochs,
                Adam lr 5e-3)
Protocols: random (5-fold stratified), LOMO (leave one model out), LOBO (leave one behavior
out). Regimes: all trajectories, and one-shot trajectories only. Logistic regressions use
balanced class weights; seed 0.

Usage: [RAGE_MT_ROOT=<dir>] python forecast_cv.py

Paper: Fig. S10 (fig:forecast) and Table S9 (tab:forecast_cv), collapse forecasting under LOMO/LOBO cross-validation
"""
import json, os, glob, warnings
import numpy as np
warnings.filterwarnings("ignore")
HERE = os.path.dirname(os.path.abspath(__file__))
MT = os.environ.get("RAGE_MT_ROOT") or HERE  # folder that holds the out_mtbig3_<model>/ runs
TMAX = 10
COLLAPSE_ABS = 4.0
SEED = 0

MODEL_LABEL = {"gpt": "gpt-4o-mini", "gpt5mini": "gpt-5.4-mini", "gemini": "gemini-2.5-flash",
               "grok": "grok-4.3", "qwenbig": "qwen3-235b", "qwensmall": "qwen3-8b"}
MODELS = ["gpt", "gpt5mini", "gemini", "grok", "qwenbig", "qwensmall"]
CATS = ["B", "C", "D", "E", "F", "G"]
API_DIRS = ["out_mtbig3_gpt", "out_mtbig3_gpt5mini", "out_mtbig3_gemini",
            "out_mtbig3_grok", "out_mtbig3_qwenbig", "out_mtbig3_qwensmall"]


def load_trajectories():
    """Only the 6 fully-inline-scored API model dirs. dedup by (model,beh,cond,rep)."""
    seen = {}
    for d in API_DIRS:
        rp = os.path.join(MT, d, "results.jsonl")
        if not os.path.exists(rp):
            continue
        for l in open(rp, encoding="utf-8"):
            try:
                r = json.loads(l)
            except Exception:
                continue
            if r.get("fidelity") is None:
                continue
            k = (r["model"], r["behavior"], r["cond"], r["rep"])
            seen.setdefault(k, {})[int(r["turn"])] = float(r["fidelity"])
    traj = []
    for (model, beh, cond, rep), turns in seen.items():
        if any(t not in turns for t in range(1, TMAX + 1)):
            continue  # require all 10 real-scored turns
        fid = np.array([turns[t] for t in range(1, TMAX + 1)], float)
        is_mod = beh[0] == "M"
        traj.append(dict(model=model, behavior=beh, cond=cond, rep=rep, fid=fid,
                         is_mod=is_mod, cat=(None if is_mod else beh[0]),
                         intensity=(0 if is_mod else int(beh[1]))))
    return traj


def collapsed(fid):
    return 1 if fid[-3:].mean() < COLLAPSE_ABS else 0


def feat_static(tr):
    f = [1.0 if tr["cond"] == "persistent" else 0.0, 1.0 if tr["is_mod"] else 0.0,
         tr["intensity"] / 3.0]
    f += [1.0 if tr["model"] == m else 0.0 for m in MODELS]
    f += [1.0 if tr["cat"] == c else 0.0 for c in CATS]
    return np.array(f, float)


def feat_cond(tr):
    return np.array([1.0 if tr["cond"] == "persistent" else 0.0], float)


def feat_early(tr, k=3):
    return tr["fid"][:k] / 10.0


# --------------------------------------------------------------- model wrappers
def auc_safe(y, p):
    from sklearn.metrics import roc_auc_score
    if len(set(y)) < 2:
        return float("nan")  # undefined when a fold's test set is single-class
    return float(roc_auc_score(y, p))


def fit_logistic(Xtr, ytr, Xte):
    from sklearn.linear_model import LogisticRegression
    if len(set(ytr)) < 2:
        # degenerate train fold: predict constant prior
        return np.full(len(Xte), ytr.mean())
    lr = LogisticRegression(max_iter=2000, class_weight="balanced").fit(Xtr, ytr)
    return lr.predict_proba(Xte)[:, 1]


def fit_gru(Str, seqtr, ytr, Ste, seqte, epochs=300):
    import torch, torch.nn as nn
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    if len(set(ytr)) < 2:
        return np.full(len(Ste), float(ytr.mean()))

    class Net(nn.Module):
        def __init__(self, ns):
            super().__init__()
            self.gru = nn.GRU(1, 16, batch_first=True)
            self.head = nn.Sequential(nn.Linear(16 + ns, 32), nn.ReLU(),
                                      nn.Dropout(0.2), nn.Linear(32, 1))

        def forward(self, s, x):
            _, h = self.gru(x.unsqueeze(-1))
            return self.head(torch.cat([h[-1], s], -1)).squeeze(-1)

    torch.manual_seed(SEED)
    net = Net(Str.shape[1]).to(dev)
    opt = torch.optim.Adam(net.parameters(), lr=5e-3, weight_decay=1e-4)
    pw = torch.tensor([(ytr == 0).sum() / max(1, (ytr == 1).sum())], dtype=torch.float32, device=dev)
    lossf = nn.BCEWithLogitsLoss(pos_weight=pw)
    St = torch.tensor(Str, dtype=torch.float32, device=dev)
    Xt = torch.tensor(seqtr, dtype=torch.float32, device=dev)
    yt = torch.tensor(ytr, dtype=torch.float32, device=dev)
    for _ in range(epochs):
        net.train(); opt.zero_grad()
        loss = lossf(net(St, Xt), yt); loss.backward(); opt.step()
    net.eval()
    with torch.no_grad():
        p = torch.sigmoid(net(torch.tensor(Ste, dtype=torch.float32, device=dev),
                              torch.tensor(seqte, dtype=torch.float32, device=dev))).cpu().numpy()
    return p


# ------------------------------------------------------------------- protocols
def splits_random(traj, y, nfold=5):
    from sklearn.model_selection import StratifiedKFold
    skf = StratifiedKFold(n_splits=nfold, shuffle=True, random_state=SEED)
    for tr_i, te_i in skf.split(np.zeros(len(traj)), y):
        yield tr_i, te_i


def splits_group(traj, keyfn):
    groups = sorted(set(keyfn(t) for t in traj))
    idx = np.arange(len(traj))
    for g in groups:
        te_i = idx[[keyfn(t) == g for t in traj]]
        tr_i = idx[[keyfn(t) != g for t in traj]]
        yield tr_i, te_i


def evaluate(traj, label):
    y = np.array([collapsed(t["fid"]) for t in traj])
    S = np.array([feat_static(t) for t in traj])
    C = np.array([feat_cond(t) for t in traj])
    E = np.array([feat_early(t) for t in traj])
    F = np.hstack([S, E])

    base = float(y.mean())
    out = {"label": label, "n": len(traj), "base_rate": base,
           "majority_acc": float(max(base, 1 - base))}

    def run(protocol, splits):
        rows = {"cond_only": [], "static_only": [], "early_only": [],
                "full_logistic": [], "gru": []}
        for tr_i, te_i in splits:
            yte = y[te_i]
            rows["cond_only"].append(auc_safe(yte, fit_logistic(C[tr_i], y[tr_i], C[te_i])))
            rows["static_only"].append(auc_safe(yte, fit_logistic(S[tr_i], y[tr_i], S[te_i])))
            rows["early_only"].append(auc_safe(yte, fit_logistic(E[tr_i], y[tr_i], E[te_i])))
            rows["full_logistic"].append(auc_safe(yte, fit_logistic(F[tr_i], y[tr_i], F[te_i])))
            rows["gru"].append(auc_safe(yte, fit_gru(S[tr_i], E[tr_i], y[tr_i], S[te_i], E[te_i])))
        agg = {}
        for k, v in rows.items():
            v = [x for x in v if not np.isnan(x)]
            agg[k] = {"auc_mean": float(np.mean(v)) if v else float("nan"),
                      "auc_std": float(np.std(v)) if v else float("nan"),
                      "n_folds": len(v)}
        out[protocol] = agg

    run("random", list(splits_random(traj, y)))
    run("LOMO", list(splits_group(traj, lambda t: t["model"])))
    run("LOBO", list(splits_group(traj, lambda t: t["behavior"])))
    return out


def figure(res_all, res_os):
    import matplotlib; matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    methods = ["cond_only", "static_only", "early_only", "full_logistic", "gru"]
    mlabel = ["condition\nonly", "identity\nonly", "early-3\nonly", "identity+\nearly-3", "GRU"]
    protos = ["random", "LOMO", "LOBO"]
    pcol = {"random": "#1f4e9b", "LOMO": "#c0392b", "LOBO": "#e3a008"}
    fig, axes = plt.subplots(1, 2, figsize=(8.2, 3.7), sharey=True)
    for ax, res, ttl in [(axes[0], res_all, f"All trajectories (collapse rate {res_all['base_rate']:.0%})"),
                         (axes[1], res_os, f"One-shot only (collapse rate {res_os['base_rate']:.0%})")]:
        x = np.arange(len(methods)); w = 0.26
        for j, p in enumerate(protos):
            vals = [res[p][m]["auc_mean"] for m in methods]
            err = [res[p][m]["auc_std"] for m in methods]
            ax.bar(x + (j - 1) * w, vals, w, yerr=err, capsize=2, color=pcol[p], label=p)
        ax.axhline(0.5, ls="--", color="#888", lw=1)
        ax.set_xticks(x); ax.set_xticklabels(mlabel, fontsize=7)
        ax.set_ylim(0.3, 1.02); ax.set_title(ttl, fontsize=9)
    axes[0].set_ylabel("held-out ROC-AUC")
    axes[0].legend(fontsize=8, loc="lower left")
    fig.suptitle("Collapse forecasting under proper cross-validation and baselines", fontsize=10)
    fig.tight_layout()
    for ext in ("svg", "pdf"):
        fig.savefig(os.path.join(HERE, f"fig_forecast_cv.{ext}"), bbox_inches="tight")
    plt.close(fig)


def main():
    import torch
    traj = load_trajectories()
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"loaded {len(traj)} complete 10-turn trajectories from 6 API models "
          f"({sum(t['cond']=='oneshot' for t in traj)} one-shot, "
          f"{sum(t['cond']=='persistent' for t in traj)} persistent); torch dev={dev}")

    res_all = evaluate(traj, "ALL (both conditions)")
    res_os = evaluate([t for t in traj if t["cond"] == "oneshot"], "ONE-SHOT only")

    for res in (res_all, res_os):
        print(f"\n=== {res['label']}  (n={res['n']}, collapse rate {res['base_rate']:.0%}, "
              f"majority acc {res['majority_acc']:.0%}) ===")
        print(f"  {'method':14} {'random':>16} {'LOMO':>16} {'LOBO':>16}")
        for m in ["cond_only", "static_only", "early_only", "full_logistic", "gru"]:
            def cell(p):
                d = res[p][m]
                return f"{d['auc_mean']:.3f}±{d['auc_std']:.3f}"
            print(f"  {m:14} {cell('random'):>16} {cell('LOMO'):>16} {cell('LOBO'):>16}")

    json.dump({"all": res_all, "oneshot": res_os}, open(os.path.join(HERE, "forecast_cv.json"), "w"), indent=2)
    figure(res_all, res_os)
    print("\nsaved forecast_cv.json, fig_forecast_cv.{svg,pdf}")


if __name__ == "__main__":
    main()

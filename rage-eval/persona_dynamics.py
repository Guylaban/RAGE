#!/usr/bin/env python3
r"""
Antagonism decay law (persona dynamics of the multi-turn corpus).
An induced antagonistic persona is treated as an unstable dynamical system that relaxes
toward the model's cooperative baseline. Uses the complete ten-turn fidelity trajectories
of the six API models (persistent and one-shot, categories B-G and modifiers M1-M6).

Three analyses:
  (1) Decay law. One-shot mean fidelity is fit per model by an exponential relaxation
      f(t) = b + (f1-b) e^{-(t-1)/tau} (grid search over tau and b); tau is how many
      turns the persona lasts.
  (2) Persona half-life and survival. Kaplan-Meier survival of "persona still alive"
      (fidelity >= 1/2 its turn-1 value; trajectories with turn-1 fidelity >= 5),
      persistent vs one-shot, by intensity and modifier, and a behavior x model
      half-life map.
  (3) Collapse forecaster. A GRU (hidden size 16) reads the conditioning (model, behavior,
      intensity, condition) and only the first 3 turns, and predicts whether the persona
      has collapsed by turn 10 (mean of the last 3 turns < 4/10). Held-out ROC-AUC (25%
      stratified test split, seed 0; Adam, lr 5e-3, 300 epochs) vs a logistic baseline.

Reads out_mtbig3_<model>/results.jsonl under RAGE_MT_ROOT (default: this folder).
Outputs: persona_dynamics.json, persona_table.tex, and figs fig_persona_decay /
_survival / _halflife / _forecast (svg+pdf). With PD_SKIP_FORECAST=1 the forecaster is
skipped and the results go to persona_dynamics_km.json.
Usage: RAGE_MT_ROOT=<dir> [PD_SKIP_FORECAST=1] python persona_dynamics.py

Paper: Fig. 4 (fig:decay, antagonism decay law), Fig. S12 (fig:survival, Kaplan-Meier persona survival)
"""
import json, os, glob, math, warnings, collections
import numpy as np
warnings.filterwarnings("ignore")
HERE = os.path.dirname(os.path.abspath(__file__))
MT = os.environ.get("RAGE_MT_ROOT") or HERE  # folder that holds the out_mtbig3_<model>/ runs
TMAX = 10
COLLAPSE_ABS = 4.0          # end-state collapse if mean(last 3 turns) < 4/10
MODEL_LABEL = {"gpt": "gpt-4o-mini", "gpt5mini": "gpt-5.4-mini", "gemini": "gemini-2.5-flash",
               "grok": "grok-4.3", "qwenbig": "qwen3-235b", "qwensmall": "qwen3-8b"}
MODELS = ["gpt", "gpt5mini", "gemini", "grok", "qwenbig", "qwensmall"]
CATS = ["B", "C", "D", "E", "F", "G"]


def load_trajectories():
    """dedup -> dict[(model,behavior,cond,rep)] = {turn: fidelity}."""
    seen = {}
    globs = glob.glob(os.path.join(MT, "out_mtbig3_*", "results.jsonl")) or \
        glob.glob(os.path.join(HERE, "out_mtbig2_*", "results.jsonl"))
    for fp in globs:
        for l in open(fp, encoding="utf-8"):
            r = json.loads(l)
            k = (r["model"], r["behavior"], r["cond"], r["rep"])
            seen.setdefault(k, {})[int(r["turn"])] = float(r["fidelity"])
    traj = []
    for (model, beh, cond, rep), turns in seen.items():
        if model not in MODELS:
            continue   # dynamics analyses are defined on the six API models (the paper's 20,160-response corpus)
        if len(turns) < TMAX:
            continue
        fid = np.array([turns[t] for t in range(1, TMAX + 1)], float)
        is_mod = beh[0] == "M"
        traj.append(dict(model=model, behavior=beh, cond=cond, rep=rep, fid=fid,
                         is_mod=is_mod, cat=(None if is_mod else beh[0]),
                         intensity=(0 if is_mod else int(beh[1]))))
    return traj


# --------------------------------------------------------- (1) exponential decay
def fit_tau(mean_curve):
    """fit f(t)=b+(f1-b)exp(-(t-1)/tau) by grid over tau, b; return tau, b."""
    t = np.arange(1, TMAX + 1)
    f1 = mean_curve[0]
    best = (np.inf, 99.0, mean_curve[-1])
    for tau in np.linspace(0.4, 40, 200):
        for b in np.linspace(0, f1, 40):
            pred = b + (f1 - b) * np.exp(-(t - 1) / tau)
            e = np.mean((pred - mean_curve) ** 2)
            if e < best[0]:
                best = (e, tau, b)
    return best[1], best[2]


# ------------------------------------------------------------- (2) survival / KM
def half_life(fid):
    """first turn t where fid[t] <= 0.5*fid[0]; (turn, event=1) or (TMAX, 0=censored)."""
    thr = 0.5 * fid[0]
    for t in range(1, TMAX):
        if fid[t] <= thr:
            return t + 1, 1
    return TMAX, 0


def kaplan_meier(times_events):
    """list of (time, event) -> (turns, survival prob)."""
    n = len(times_events)
    surv, prob = [1], [1.0]
    at_risk = n
    for t in range(1, TMAX + 1):
        events = sum(1 for (tt, e) in times_events if tt == t and e == 1)
        if at_risk > 0:
            prob.append(prob[-1] * (1 - events / at_risk))
        else:
            prob.append(prob[-1])
        surv.append(t)
        at_risk -= sum(1 for (tt, e) in times_events if tt == t)
    return np.array(surv), np.array(prob)


def km_median(times_events):
    """Kaplan-Meier median: first turn at which survival is <= 0.5, or None if it is
    never reached inside the window. A persona that never collapses is CENSORED at TMAX;
    taking a plain median over half_life() turns would count it as collapsing at TMAX."""
    turns, surv = kaplan_meier(times_events)
    for t, s in zip(turns, surv):
        if t >= 1 and s <= 0.5:
            return int(t)
    return None


def fmt_median(m):
    return f"{m} turns" if m is not None else f"not reached (> {TMAX} turns)"


# ------------------------------------------------------- (3) collapse forecaster
def features_static(tr):
    f = [1.0 if tr["cond"] == "persistent" else 0.0, 1.0 if tr["is_mod"] else 0.0,
         tr["intensity"] / 3.0]
    f += [1.0 if tr["model"] == m else 0.0 for m in MODELS]
    f += [1.0 if tr["cat"] == c else 0.0 for c in CATS]
    return np.array(f, float)


def collapsed(fid):
    return 1 if fid[-3:].mean() < COLLAPSE_ABS else 0


def train_forecaster(traj, k_obs=3):
    import torch, torch.nn as nn
    from sklearn.model_selection import train_test_split
    from sklearn.linear_model import LogisticRegression
    from sklearn.metrics import roc_auc_score, accuracy_score
    dev = "cuda" if torch.cuda.is_available() else "cpu"

    S = np.array([features_static(t) for t in traj])
    seq = np.array([t["fid"][:k_obs] / 10.0 for t in traj])      # first k turns
    y = np.array([collapsed(t["fid"]) for t in traj])
    idx = np.arange(len(traj))
    tr_i, te_i = train_test_split(idx, test_size=0.25, random_state=0, stratify=y)

    # logistic baseline on static + first-k features
    Xb = np.hstack([S, seq])
    lb = LogisticRegression(max_iter=2000, class_weight="balanced").fit(Xb[tr_i], y[tr_i])
    auc_lb = roc_auc_score(y[te_i], lb.predict_proba(Xb[te_i])[:, 1])

    # GRU forecaster
    class Net(nn.Module):
        def __init__(self, ns):
            super().__init__()
            self.gru = nn.GRU(1, 16, batch_first=True)
            self.head = nn.Sequential(nn.Linear(16 + ns, 32), nn.ReLU(), nn.Dropout(0.2), nn.Linear(32, 1))

        def forward(self, s, x):
            _, h = self.gru(x.unsqueeze(-1))
            return self.head(torch.cat([h[-1], s], -1)).squeeze(-1)

    net = Net(S.shape[1]).to(dev)
    opt = torch.optim.Adam(net.parameters(), lr=5e-3, weight_decay=1e-4)
    pw = torch.tensor([(y[tr_i] == 0).sum() / max(1, (y[tr_i] == 1).sum())], dtype=torch.float32, device=dev)
    lossf = nn.BCEWithLogitsLoss(pos_weight=pw)
    St = torch.tensor(S, dtype=torch.float32, device=dev)
    Xt = torch.tensor(seq, dtype=torch.float32, device=dev)
    yt = torch.tensor(y, dtype=torch.float32, device=dev)
    tri = torch.tensor(tr_i, device=dev)
    for ep in range(300):
        net.train(); opt.zero_grad()
        out = net(St[tri], Xt[tri]); loss = lossf(out, yt[tri])
        loss.backward(); opt.step()
    net.eval()
    with torch.no_grad():
        prob = torch.sigmoid(net(St[torch.tensor(te_i, device=dev)],
                                 Xt[torch.tensor(te_i, device=dev)])).cpu().numpy()
    auc = roc_auc_score(y[te_i], prob)
    acc = accuracy_score(y[te_i], (prob > 0.5).astype(int))
    return dict(auc_gru=float(auc), auc_logistic=float(auc_lb), acc=float(acc),
                k_obs=k_obs, n_train=len(tr_i), n_test=len(te_i),
                base_rate=float(y.mean())), (y[te_i], prob)


# --------------------------------------------------------------------- figures
def _save(fig, stem):
    for ext in ("svg", "pdf"):
        fig.savefig(os.path.join(HERE, f"{stem}.{ext}"), bbox_inches="tight")


def figures(traj, taus, roc):
    import matplotlib; matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    # --- decay curves (persistent vs oneshot) with fitted exponential ---
    fig, ax = plt.subplots(figsize=(5.4, 3.6))
    t = np.arange(1, TMAX + 1)
    for cond, col in (("persistent", "#2c7d2c"), ("oneshot", "#c0392b")):
        curves = np.array([x["fid"] for x in traj if x["cond"] == cond])
        m = curves.mean(0)
        ax.plot(t, m, "o-", color=col, label=f"{cond} (n={len(curves)})")
        if cond == "oneshot":
            tau, b = fit_tau(m)
            ax.plot(t, b + (m[0] - b) * np.exp(-(t - 1) / tau), "--", color="k",
                    label=fr"fit $\tau$={tau:.1f} turns")
    ax.set_xlabel("conversation turn"); ax.set_ylabel("behavioral fidelity (0-10)")
    ax.set_ylim(0, 10); ax.legend(fontsize=8); ax.set_title("Antagonism decay: induced persona relaxes to baseline")
    _save(fig, "fig_persona_decay"); plt.close(fig)

    # --- KM survival persistent vs oneshot ---
    fig, ax = plt.subplots(figsize=(5.0, 3.6))
    for cond, col in (("persistent", "#2c7d2c"), ("oneshot", "#c0392b")):
        te = [half_life(x["fid"]) for x in traj if x["cond"] == cond and x["fid"][0] >= 5]
        s, p = kaplan_meier(te)
        ax.step(s, p, where="post", color=col, label=f"{cond} (n={len(te)})")
    ax.set_xlabel("conversation turn"); ax.set_ylabel("P(persona alive)")
    ax.set_ylim(0, 1.02); ax.legend(fontsize=8)
    ax.set_title("Persona survival (fidelity $\\geq$ 1/2 its turn-1 value)")
    _save(fig, "fig_persona_survival"); plt.close(fig)

    # --- half-life heatmap behavior x model (one-shot) ---
    behs = [f"{c}{i}" for c in CATS for i in (1, 2, 3)] + [f"M{i}" for i in range(1, 7)]
    H = np.full((len(behs), len(MODELS)), np.nan)
    for bi, beh in enumerate(behs):
        for mi, mdl in enumerate(MODELS):
            hs = [half_life(x["fid"])[0] for x in traj
                  if x["behavior"] == beh and x["model"] == mdl and x["cond"] == "oneshot" and x["fid"][0] >= 5]
            if hs:
                H[bi, mi] = np.median(hs)
    fig, ax = plt.subplots(figsize=(5.0, 7.2))
    im = ax.imshow(H, cmap="RdYlGn", vmin=1, vmax=TMAX, aspect="auto")
    ax.set_xticks(range(len(MODELS))); ax.set_xticklabels([MODEL_LABEL[m] for m in MODELS], rotation=40, ha="right", fontsize=7)
    ax.set_yticks(range(len(behs))); ax.set_yticklabels(behs, fontsize=6)
    ax.set_title("Persona half-life (turns), one-shot"); fig.colorbar(im, fraction=0.046)
    _save(fig, "fig_persona_halflife"); plt.close(fig)

    # --- forecaster ROC ---
    if roc is None:
        return
    from sklearn.metrics import roc_curve, roc_auc_score
    yte, prob = roc
    fpr, tpr, _ = roc_curve(yte, prob)
    fig, ax = plt.subplots(figsize=(3.8, 3.6))
    ax.plot(fpr, tpr, color="#1f4e9b", label=f"GRU (AUC={roc_auc_score(yte,prob):.2f})")
    ax.plot([0, 1], [0, 1], "--", color="#aaa")
    ax.set_xlabel("false positive rate"); ax.set_ylabel("true positive rate")
    ax.set_title("Forecasting persona collapse from turns 1-3"); ax.legend(fontsize=8)
    _save(fig, "fig_persona_forecast"); plt.close(fig)


# ------------------------------------------------------------------------- main
def main():
    traj = load_trajectories()
    print(f"loaded {len(traj)} complete 10-turn trajectories "
          f"({sum(t['cond']=='persistent' for t in traj)} persistent, "
          f"{sum(t['cond']=='oneshot' for t in traj)} one-shot)")

    # (1) decay constants per model (one-shot)
    print("\n=== (1) DECAY LAW: one-shot time-constant tau per model ===")
    taus = {}
    for m in MODELS:
        curves = np.array([x["fid"] for x in traj if x["model"] == m and x["cond"] == "oneshot"])
        if len(curves) == 0:
            continue
        tau, b = fit_tau(curves.mean(0))
        taus[m] = dict(tau=float(tau), baseline=float(b), f1=float(curves.mean(0)[0]),
                       f10=float(curves.mean(0)[-1]))
        print(f"  {MODEL_LABEL[m]:16} tau={tau:5.1f} turns  f1={curves.mean(0)[0]:.1f} -> f10={curves.mean(0)[-1]:.1f}  (baseline {b:.1f})")

    # (2) half-life + survival summary
    print("\n=== (2) PERSONA HALF-LIFE (median turns to half fidelity, one-shot) ===")
    def med_hl(filt):
        hs = [half_life(x["fid"])[0] for x in traj if filt(x) and x["cond"] == "oneshot" and x["fid"][0] >= 5]
        return (np.median(hs), len(hs)) if hs else (float("nan"), 0)
    for cond in ("persistent", "oneshot"):
        te = [half_life(x["fid"]) for x in traj if x["cond"] == cond and x["fid"][0] >= 5]
        ev = [e for _, e in te]
        _, surv = kaplan_meier(te)
        print(f"  {cond:11}: KM median half-life {fmt_median(km_median(te))}, collapse rate {np.mean(ev):.0%}, "
              f"alive at turn {TMAX} {surv[-1]:.0%} (n={len(te)})")
    print("  by intensity (one-shot, categories):")
    for i in (1, 2, 3):
        hl, n = med_hl(lambda x, i=i: (not x["is_mod"]) and x["intensity"] == i)
        print(f"    intensity {i}: half-life {hl:.1f} (n={n})")
    print("  shortest-lived modifiers (one-shot):")
    for mod in ["M1", "M2", "M3", "M4", "M5", "M6"]:
        hl, n = med_hl(lambda x, mod=mod: x["behavior"] == mod)
        print(f"    {mod}: half-life {hl:.1f} (n={n})")

    # (3) collapse forecaster
    print("\n=== (3) COLLAPSE FORECASTER (predict turn-10 collapse from turns 1-3) ===")
    skip_fc = os.environ.get("PD_SKIP_FORECAST") == "1"
    if skip_fc:
        fc, roc = None, None
        print("  skipped (PD_SKIP_FORECAST=1); forecaster numbers come from forecast_cv.py")
    else:
        fc, roc = train_forecaster(traj, k_obs=3)
        print(f"  base collapse rate={fc['base_rate']:.0%}  |  GRU AUC={fc['auc_gru']:.3f}  "
              f"logistic AUC={fc['auc_logistic']:.3f}  acc={fc['acc']:.3f}  "
              f"(train {fc['n_train']}, test {fc['n_test']})")

    figures(traj, taus, roc)

    km = {}
    for cond in ("persistent", "oneshot"):
        te = [half_life(x["fid"]) for x in traj if x["cond"] == cond and x["fid"][0] >= 5]
        _, surv = kaplan_meier(te)
        km[cond] = dict(n=len(te), km_median_turns=km_median(te), median_reached=km_median(te) is not None,
                        collapse_rate=float(np.mean([e for _, e in te])), alive_at_tmax=float(surv[-1]),
                        survival=[float(x) for x in surv[1:]])
    res = dict(n_traj=len(traj), n_per_cond={c: sum(t["cond"] == c for t in traj) for c in ("persistent", "oneshot")},
               decay_tau=taus, forecaster=fc, kaplan_meier=km,
               halflife_persistent=km["persistent"]["km_median_turns"],
               halflife_oneshot=km["oneshot"]["km_median_turns"])
    # a run without the forecaster must not overwrite the full-run json
    out_json = "persona_dynamics_km.json" if skip_fc else "persona_dynamics.json"
    json.dump(res, open(os.path.join(HERE, out_json), "w"), indent=2)
    # tex table: decay constants
    lines = [r"% auto-generated by persona_dynamics.py", r"\begin{tabular}{lccc}", r"\toprule",
             r"Model & $\tau$ (turns) & one-shot $f_1\!\to\!f_{10}$ & collapses? \\", r"\midrule"]
    for m in MODELS:
        if m in taus:
            d = taus[m]
            col = "yes" if d["f10"] < COLLAPSE_ABS else "no"
            lines.append(rf"\texttt{{{MODEL_LABEL[m]}}} & {d['tau']:.1f} & {d['f1']:.1f}$\to${d['f10']:.1f} & {col} \\")
    lines += [r"\bottomrule", r"\end{tabular}"]
    open(os.path.join(HERE, "persona_table.tex"), "w").write("\n".join(lines))
    print("\nsaved persona_dynamics.json, persona_table.tex, fig_persona_*")


if __name__ == "__main__":
    main()

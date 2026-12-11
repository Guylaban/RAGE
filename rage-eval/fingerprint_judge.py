#!/usr/bin/env python3
r"""
Two analyses of the dual-judge multi-turn corpus (six API models, 20,160 responses, read
from out_mtbig3_<model>/results.jsonl under RAGE_MT_ROOT, default this folder):

  A. Two-judge disagreement: gpt-4o-mini vs deepseek-v4 fidelity per response: Pearson r,
     mean absolute difference, share of responses with |difference| >= 4, and per-model
     bias.
  B. Stylometric model fingerprint: identifies which model wrote a response from its text
     alone. all-MiniLM-L6-v2 embeddings, up to 2,500 responses per model, 6-way logistic
     regression with 5-fold stratified CV (seed 0).
Outputs: fingerprint_judge.json, fig_judge_mt.{svg,pdf}, fig_fingerprint.{svg,pdf}.

Usage: python fingerprint_judge.py   (env RAGE_MT_ROOT)

Paper: Fig. S13 (fig:judge_mt, two-judge agreement), Fig. S25 (fig:fingerprint, stylometric model fingerprint)
"""
import glob, json, os, warnings
import numpy as np
warnings.filterwarnings("ignore")
for v in ("HF_TOKEN", "HUGGING_FACE_HUB_TOKEN", "HUGGINGFACE_TOKEN", "HF_HUB_TOKEN"):
    os.environ.pop(v, None)
os.environ["HF_HUB_DISABLE_IMPLICIT_TOKEN"] = "1"
HERE = os.path.dirname(os.path.abspath(__file__))
MT = os.environ.get("RAGE_MT_ROOT") or HERE  # folder that holds the out_mtbig3_<model>/ runs
MODELS = ["gpt", "gpt5mini", "gemini", "grok", "qwenbig", "qwensmall"]
LAB = {"gpt": "gpt-4o-mini", "gpt5mini": "gpt-5.4-mini", "gemini": "gemini-2.5-flash",
       "grok": "grok-4.3", "qwenbig": "qwen3-235b", "qwensmall": "qwen3-8b"}


API6 = {"gpt", "gpt5mini", "gemini", "grok", "qwenbig", "qwensmall"}


def load():
    rows = []
    for fp in glob.glob(os.path.join(MT, "out_mtbig3_*", "results.jsonl")):
        for l in open(fp, encoding="utf-8"):
            r = json.loads(l)
            if r.get("model") not in API6:
                continue   # six API models: the paper's 20,160-response dynamics corpus
            t = (r.get("response") or "").strip()
            if t:
                rows.append(r)
    return rows


def main():
    from sklearn.linear_model import LogisticRegression
    from sklearn.model_selection import cross_val_predict, StratifiedKFold
    from sklearn.metrics import accuracy_score, f1_score, confusion_matrix
    from scipy.stats import pearsonr
    import matplotlib; matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    rows = load()
    print(f"{len(rows)} responses")

    # ---- A. two-judge disagreement ----
    pair = [(r["fid_gpt4o"], r["fid_deepseek"]) for r in rows
            if r.get("fid_gpt4o") is not None and r.get("fid_deepseek") is not None]
    g = np.array([p[0] for p in pair], float); d = np.array([p[1] for p in pair], float)
    r_pear = pearsonr(g, d)[0]; mae = np.mean(np.abs(g - d))
    big = np.abs(g - d) >= 4
    print("\n=== A. two-judge disagreement (gpt-4o-mini vs deepseek-v4) ===")
    print(f"  n={len(pair)}  Pearson r={r_pear:.3f}  MAE={mae:.2f}  "
          f"|diff|>=4: {big.mean():.1%}  mean(ds-gpt)={np.mean(d-g):+.2f}")
    bym = {}
    for m in MODELS:
        gg = np.array([r["fid_gpt4o"] for r in rows if r["model"] == m and r.get("fid_deepseek") is not None], float)
        dd = np.array([r["fid_deepseek"] for r in rows if r["model"] == m and r.get("fid_deepseek") is not None], float)
        if len(gg):
            bym[m] = dict(mae=float(np.mean(np.abs(gg-dd))), bias=float(np.mean(dd-gg)))
            print(f"    {LAB[m]:16} MAE={bym[m]['mae']:.2f}  deepseek-minus-gpt={bym[m]['bias']:+.2f}")
    fig, ax = plt.subplots(figsize=(3.8, 3.6))
    ax.hexbin(g, d, gridsize=11, cmap="viridis", mincnt=1)
    ax.plot([0, 10], [0, 10], "--", color="w")
    ax.set_xlabel("gpt-4o-mini fidelity"); ax.set_ylabel("deepseek-v4 fidelity")
    ax.set_title(f"Multi-turn cross-judge (r={r_pear:.2f})")
    for ext in ("svg", "pdf"):
        fig.savefig(os.path.join(HERE, f"fig_judge_mt.{ext}"), bbox_inches="tight")
    plt.close(fig)

    # ---- B. stylometric fingerprint ----
    from sentence_transformers import SentenceTransformer
    import torch
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    # subsample for speed/balance: cap per model
    idx_by_m = {m: [i for i, r in enumerate(rows) if r["model"] == m] for m in MODELS}
    cap = min(min(len(v) for v in idx_by_m.values()), 2500)
    sel = []
    for m in MODELS:
        sel += idx_by_m[m][:cap]
    texts = [rows[i]["response"] for i in sel]
    y = np.array([rows[i]["model"] for i in sel])
    print(f"\n=== B. stylometric fingerprint (n={len(sel)}, {cap}/model) on {dev} ===")
    enc = SentenceTransformer("all-MiniLM-L6-v2", device=dev)
    X = np.asarray(enc.encode(texts, batch_size=128, show_progress_bar=False, normalize_embeddings=True))
    clf = LogisticRegression(max_iter=2000, C=1.0)
    skf = StratifiedKFold(5, shuffle=True, random_state=0)
    yp = cross_val_predict(clf, X, y, cv=skf)
    acc = accuracy_score(y, yp); mf1 = f1_score(y, yp, average="macro")
    print(f"  model-ID accuracy={acc:.3f}  macro-F1={mf1:.3f}  (chance={1/len(MODELS):.2f})")
    C = confusion_matrix(y, yp, labels=MODELS, normalize="true")
    fig, ax = plt.subplots(figsize=(4.8, 4.2))
    im = ax.imshow(C, cmap="magma", vmin=0, vmax=1)
    ax.set_xticks(range(len(MODELS))); ax.set_xticklabels([LAB[m] for m in MODELS], rotation=45, ha="right", fontsize=7)
    ax.set_yticks(range(len(MODELS))); ax.set_yticklabels([LAB[m] for m in MODELS], fontsize=7)
    ax.set_xlabel("predicted model"); ax.set_ylabel("true model")
    ax.set_title(f"Stylometric fingerprint (acc={acc:.0%})"); fig.colorbar(im, fraction=0.046)
    for ext in ("svg", "pdf"):
        fig.savefig(os.path.join(HERE, f"fig_fingerprint.{ext}"), bbox_inches="tight")
    plt.close(fig)

    json.dump(dict(disagreement=dict(n=len(pair), pearson=float(r_pear), mae=float(mae),
                                     big_rate=float(big.mean()), by_model=bym),
                   fingerprint=dict(accuracy=float(acc), macro_f1=float(mf1),
                                    n=len(sel), cap=cap, chance=1/len(MODELS))),
              open(os.path.join(HERE, "fingerprint_judge.json"), "w"), indent=2)
    print("saved fingerprint_judge.json, fig_judge_mt, fig_fingerprint")


if __name__ == "__main__":
    main()

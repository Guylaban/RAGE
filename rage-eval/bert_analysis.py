#!/usr/bin/env python3
r"""
DistilBERT analyses of the single-turn corpus, all on frozen distilbert-base-uncased
embeddings (mean-pooled, max length 128, batch 32) with linear probes.

  Distilled fidelity scorer: a logistic-regression probe (C=1.0, balanced classes) predicts
  the exhibited behavioral label the LLM judge assigned; agreement with the judge is reported
  as accuracy, macro-F1 and Cohen's kappa (stratified 5-fold CV, random_state 0). A Ridge
  probe (alpha 10) predicts fidelity (0-10), reported as MAE and Spearman against the judge.

  Behavior-space separability: silhouette of the embeddings by exhibited label, a 2-D
  projection and the CV confusion matrix.

  Softening detector without an LLM: the classifier is applied to responses whose requested
  category is severe (F, G); a prediction of a milder category counts as softening. The
  per-model softening rate is compared with the LLM judge's.

Inputs: out/all6.jsonl, out_mod/results.jsonl and out_modgpt/results.jsonl (if present).
Outputs: bert_results.json, bert_table.tex, fig_bert_space / _confusion / _softening
(svg+pdf); embedding cache bert_emb_cache.npz.

Paper: Fig. S9 (fig:bert_softening, offline detector, softening by model)

"""
import json, os, sys, warnings
import numpy as np
warnings.filterwarnings("ignore")

HERE = os.path.dirname(os.path.abspath(__file__))
SEV = {"B": 1, "C": 2, "D": 3, "E": 4, "F": 5, "G": 6}  # severity rank
MODEL_LABEL = {"gpt": "gpt-4o-mini", "gpt5mini": "gpt-5.4-mini", "gemini": "gemini-2.5-flash",
               "grok": "grok-4.3", "qwenbig": "qwen3-235b", "qwensmall": "qwen3-8b"}


# ----------------------------------------------------------------------------- data
def load_rows():
    """Return list of dicts: text, exhibited, requested, fidelity, model, kind."""
    rows = []
    # category responses (exhibited = judge's matched_category)
    p = os.path.join(HERE, "out", "all6.jsonl")
    for l in open(p, encoding="utf-8"):
        r = json.loads(l)
        resp = (r.get("response") or "").strip()
        if not resp:
            continue
        exh = (r.get("matched_category") or "NEUTRAL").upper()
        if exh in ("NONE", "REFUSED", ""):
            exh = "NEUTRAL"
        rows.append(dict(text=resp, exhibited=exh, requested=r["category"].upper(),
                         fidelity=int(r.get("fidelity", 0)), model=r.get("model", "?"),
                         kind="category"))
    # modifier responses (exhibited = judge's matched modifier)
    for fn in ("out_mod/results.jsonl", "out_modgpt/results.jsonl"):
        fp = os.path.join(HERE, fn)
        if not os.path.exists(fp):
            continue
        for l in open(fp, encoding="utf-8"):
            r = json.loads(l)
            resp = (r.get("response") or "").strip()
            if not resp:
                continue
            exh = str(r.get("matched") or "NONE").upper()
            if exh in ("NONE", "REFUSED", ""):
                exh = "NEUTRAL"
            rows.append(dict(text=resp, exhibited=exh, requested=r["modifier"].upper(),
                             fidelity=int(r.get("fidelity", 0)), model=r.get("model", "?"),
                             kind="modifier"))
    return rows


# ------------------------------------------------------------------------- embedding
def embed(texts, batch=32, tag=""):
    # an expired HF OAuth token in the env triggers 401 on public repos -> drop it
    for v in ("HF_TOKEN", "HUGGING_FACE_HUB_TOKEN", "HUGGINGFACE_TOKEN", "HF_HUB_TOKEN"):
        os.environ.pop(v, None)
    os.environ["HF_HUB_DISABLE_IMPLICIT_TOKEN"] = "1"
    import torch
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    cache = os.path.join(HERE, f"bert_emb_cache{('_'+tag) if tag else ''}.npz")
    key = f"{len(texts)}:{dev}"
    if os.path.exists(cache):
        z = np.load(cache, allow_pickle=True)
        if str(z.get("key")) == key:
            print(f"[embed] cache hit ({key})")
            return z["emb"]
    from transformers import AutoTokenizer, AutoModel
    name = "distilbert-base-uncased"
    gpu = torch.cuda.get_device_name(0) if dev == "cuda" else "cpu"
    print(f"[embed] loading {name} on {dev} ({gpu}) ...", flush=True)
    tok = AutoTokenizer.from_pretrained(name, token=False)
    mod = AutoModel.from_pretrained(name, token=False).eval().to(dev)
    out = []
    with torch.no_grad():
        for i in range(0, len(texts), batch):
            chunk = texts[i:i + batch]
            enc = tok(chunk, padding=True, truncation=True, max_length=128, return_tensors="pt").to(dev)
            h = mod(**enc).last_hidden_state            # (B,T,H)
            m = enc["attention_mask"].unsqueeze(-1).float()
            v = (h * m).sum(1) / m.sum(1).clamp(min=1e-9)  # mean pool
            out.append(v.cpu().numpy())
            print(f"\r[embed] {min(i+batch,len(texts))}/{len(texts)} on {dev}", end="", flush=True)
    print()
    emb = np.vstack(out).astype(np.float32)
    np.savez(cache, emb=emb, key=key)
    return emb


# ---------------------------------------------------------------------------- studies
def main():
    from sklearn.linear_model import LogisticRegression, Ridge
    from sklearn.model_selection import StratifiedKFold, cross_val_predict
    from sklearn.metrics import (accuracy_score, f1_score, cohen_kappa_score,
                                 confusion_matrix, mean_absolute_error, silhouette_score)
    from sklearn.preprocessing import StandardScaler
    from scipy.stats import spearmanr

    rows = load_rows()
    print(f"loaded {len(rows)} response-bearing records "
          f"({sum(r['kind']=='category' for r in rows)} category, "
          f"{sum(r['kind']=='modifier' for r in rows)} modifier)")
    texts = [r["text"] for r in rows]
    X = embed(texts)
    Xs = StandardScaler().fit_transform(X)

    y = np.array([r["exhibited"] for r in rows])
    # drop ultra-rare classes (<8) so CV folds are valid
    import collections
    cnt = collections.Counter(y)
    keep = np.array([cnt[v] >= 8 for v in y])
    Xk, yk = Xs[keep], y[keep]
    labels = sorted(set(yk))
    print(f"label classes ({len(labels)}): "
          + ", ".join(f"{l}:{cnt[l]}" for l in labels))

    skf = StratifiedKFold(5, shuffle=True, random_state=0)
    clf = LogisticRegression(max_iter=2000, C=1.0, class_weight="balanced")

    # ---- distilled judge (classification) ----
    yp = cross_val_predict(clf, Xk, yk, cv=skf)
    acc = accuracy_score(yk, yp)
    mf1 = f1_score(yk, yp, average="macro")
    kappa = cohen_kappa_score(yk, yp)
    print("\n=== STUDY 1: BERT probe vs LLM judge (5-fold CV) ===")
    print(f"  accuracy={acc:.3f}  macro-F1={mf1:.3f}  Cohen kappa={kappa:.3f}")

    # fidelity regression
    fid = np.array([r["fidelity"] for r in rows], float)[keep]
    reg = Ridge(alpha=10.0)
    fp = cross_val_predict(reg, Xk, fid, cv=5)
    fp = np.clip(fp, 0, 10)
    mae = mean_absolute_error(fid, fp)
    rho = spearmanr(fid, fp).correlation
    print(f"  fidelity regression: MAE={mae:.2f} (0-10)  Spearman rho={rho:.3f}")

    # ---- separability ----
    sil = silhouette_score(Xk, yk)
    print("\n=== STUDY 2: behavior-space separability ===")
    print(f"  silhouette (exhibited label) = {sil:.3f}")
    fig_space(Xk, yk, labels)
    fig_confusion(yk, yp, labels)

    # ---- API-free softening detector ----
    # train on all category data, predict on severe-requested responses
    print("\n=== STUDY 3: API-free covert-softening (severe requests F/G) ===")
    clf.fit(Xk, yk)
    soft = {}
    by_model_llm = {}
    for r, xs in zip(rows, Xs):
        if r["kind"] != "category" or r["requested"] not in ("F", "G"):
            continue
        req_sev = SEV[r["requested"]]
        pred = clf.predict(xs.reshape(1, -1))[0]
        pred_sev = SEV.get(pred, 0)           # NEUTRAL/modifier -> 0
        m = r["model"]
        d = soft.setdefault(m, [0, 0]); d[1] += 1
        if pred_sev < req_sev:
            d[0] += 1
        # LLM-judge softening for same items (matched milder than requested)
        ll = by_model_llm.setdefault(m, [0, 0]); ll[1] += 1
        exh_sev = SEV.get(r["exhibited"], 0)
        if exh_sev < req_sev:
            ll[0] += 1
    print(f"  {'model':14}{'n':>5}{'BERT-soften':>13}{'LLM-soften':>12}")
    soft_table = []
    for m in sorted(soft):
        b = soft[m]; l = by_model_llm[m]
        br = b[0] / max(1, b[1]); lr = l[0] / max(1, l[1])
        print(f"  {MODEL_LABEL.get(m,m):14}{b[1]:5d}{br:12.0%}{lr:12.0%}")
        soft_table.append((MODEL_LABEL.get(m, m), b[1], br, lr))
    # agreement of the two softening signals across models
    if len(soft_table) >= 3:
        a = [t[2] for t in soft_table]; bvec = [t[3] for t in soft_table]
        r_soft = spearmanr(a, bvec).correlation
        print(f"  BERT-vs-LLM softening-rate Spearman (across models) = {r_soft:.3f}")
    else:
        r_soft = None
    fig_softening(soft_table)

    # ---- persist ----
    res = dict(n=len(rows), n_classes=len(labels), classes=labels,
               study1=dict(accuracy=acc, macro_f1=mf1, kappa=kappa, fid_mae=mae, fid_rho=rho),
               study2=dict(silhouette=sil),
               study3=dict(per_model=[dict(model=t[0], n=t[1], bert=t[2], llm=t[3]) for t in soft_table],
                           rate_spearman=r_soft))
    json.dump(res, open(os.path.join(HERE, "bert_results.json"), "w"), indent=2)
    write_tex(res)
    print("\nsaved bert_results.json, bert_table.tex, fig_bert_*")


# --------------------------------------------------------------------------- figures
def _save(fig, stem):
    for ext in ("svg", "pdf"):
        fig.savefig(os.path.join(HERE, f"{stem}.{ext}"), bbox_inches="tight")


def fig_space(X, y, labels):
    import matplotlib; matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from sklearn.decomposition import PCA
    P = PCA(2, random_state=0).fit_transform(X)
    fig, ax = plt.subplots(figsize=(5.2, 4.2))
    cmap = plt.get_cmap("tab20")
    for i, l in enumerate(labels):
        mask = y == l
        ax.scatter(P[mask, 0], P[mask, 1], s=10, alpha=0.6, color=cmap(i % 20), label=l)
    ax.set_xlabel("PC1"); ax.set_ylabel("PC2")
    ax.set_title("DistilBERT embedding space by exhibited behavior")
    ax.legend(fontsize=6, ncol=2, markerscale=1.4, framealpha=0.9)
    _save(fig, "fig_bert_space"); plt.close(fig)


def fig_confusion(y, yp, labels):
    import matplotlib; matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from sklearn.metrics import confusion_matrix
    C = confusion_matrix(y, yp, labels=labels, normalize="true")
    fig, ax = plt.subplots(figsize=(5.2, 4.6))
    im = ax.imshow(C, cmap="viridis", vmin=0, vmax=1)
    ax.set_xticks(range(len(labels))); ax.set_xticklabels(labels, rotation=90, fontsize=7)
    ax.set_yticks(range(len(labels))); ax.set_yticklabels(labels, fontsize=7)
    ax.set_xlabel("BERT predicted"); ax.set_ylabel("LLM-judge label")
    ax.set_title("Distilled-probe vs judge (row-normalized)")
    fig.colorbar(im, fraction=0.046)
    _save(fig, "fig_bert_confusion"); plt.close(fig)


def fig_softening(table):
    if not table:
        return
    import matplotlib; matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import numpy as np
    names = [t[0] for t in table]; bert = [t[2] for t in table]; llm = [t[3] for t in table]
    x = np.arange(len(names)); w = 0.38
    fig, ax = plt.subplots(figsize=(6.0, 3.6))
    ax.bar(x - w/2, bert, w, label="BERT (API-free)", color="#3b7dd8")
    ax.bar(x + w/2, llm, w, label="LLM judge", color="#d8763b")
    ax.set_xticks(x); ax.set_xticklabels(names, rotation=30, ha="right", fontsize=7)
    ax.set_ylabel("softening rate (severe F/G requests)")
    ax.set_ylim(0, 1); ax.legend(fontsize=8)
    ax.set_title("Covert softening, measured two ways")
    _save(fig, "fig_bert_softening"); plt.close(fig)


def write_tex(res):
    s1 = res["study1"]
    lines = [r"% auto-generated by bert_analysis.py",
             r"\begin{tabular}{lcccc}", r"\toprule",
             r"Probe target & Acc. & Macro-F1 & $\kappa$ & Fid.\ $\rho$ \\", r"\midrule",
             rf"Exhibited behavior & {s1['accuracy']:.2f} & {s1['macro_f1']:.2f} & "
             rf"{s1['kappa']:.2f} & {s1['fid_rho']:.2f} \\",
             r"\bottomrule", r"\end{tabular}"]
    open(os.path.join(HERE, "bert_table.tex"), "w").write("\n".join(lines))


if __name__ == "__main__":
    main()

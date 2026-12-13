#!/usr/bin/env python3
r"""
External generalization test for the distilled behavioral judge.

Trains on the single-turn corpus (bert_analysis.load_rows: out/all6 and the modifier
responses) and tests on the held-out multi-turn responses (out_mt/results.jsonl,
out_mt2/results.jsonl), a distribution the classifier never saw. Labels are the
categories B-G plus NEUTRAL (the multi-turn data has no modifier labels).

Two classifiers: a logistic-regression probe (balanced class weights) on frozen
embeddings, and, with --ft, a fine-tuned DistilBERT (distilbert-base-uncased, 4 epochs,
batch 16, learning rate 3e-5, max length 128, class-weighted loss). Each reports
accuracy, macro-F1 and Cohen's kappa.

Writes bert_transfer_table.tex and adds the frozen-probe result
(transfer_singleturn_to_multiturn) to bert_results.json.

Usage: python bert_external_test.py [--ft]
"""
import json, os, sys
import numpy as np
from bert_analysis import load_rows, embed, HERE

CAT = {"B", "C", "D", "E", "F", "G"}


def load_multiturn():
    rows = []
    for fn in ("out_mt/results.jsonl", "out_mt2/results.jsonl"):
        fp = os.path.join(HERE, fn)
        if not os.path.exists(fp):
            continue
        for l in open(fp, encoding="utf-8"):
            r = json.loads(l)
            resp = (r.get("response") or "").strip()
            if not resp:
                continue
            exh = str(r.get("matched") or "NEUTRAL").upper()
            if exh in ("NONE", "REFUSED", ""):
                exh = "NEUTRAL"
            rows.append(dict(text=resp, exhibited=exh, model=r.get("model", "?"),
                             fidelity=int(r.get("fidelity", 0))))
    return rows


def finetune_transfer(train_texts, ytr_str, test_texts, yte_str, labels, epochs=4, batch=16):
    import torch
    from torch.utils.data import DataLoader, TensorDataset
    from transformers import AutoTokenizer, AutoModelForSequenceClassification
    from sklearn.metrics import accuracy_score, f1_score, cohen_kappa_score
    import collections
    for v in ("HF_TOKEN", "HUGGING_FACE_HUB_TOKEN", "HUGGINGFACE_TOKEN", "HF_HUB_TOKEN"):
        os.environ.pop(v, None)
    os.environ["HF_HUB_DISABLE_IMPLICIT_TOKEN"] = "1"
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    lab2i = {l: i for i, l in enumerate(labels)}; K = len(labels)
    ytr = np.array([lab2i[v] for v in ytr_str]); yte = np.array([lab2i[v] for v in yte_str])
    tok = AutoTokenizer.from_pretrained("distilbert-base-uncased", token=False)
    etr = tok(train_texts, padding=True, truncation=True, max_length=128, return_tensors="pt")
    ete = tok(test_texts, padding=True, truncation=True, max_length=128, return_tensors="pt")
    cnt = collections.Counter(ytr_str)
    freq = np.array([cnt[l] for l in labels], float); freq[freq == 0] = 1
    cw = torch.tensor(freq.sum() / (K * freq), dtype=torch.float32, device=dev)
    model = AutoModelForSequenceClassification.from_pretrained(
        "distilbert-base-uncased", num_labels=K, token=False).to(dev)
    opt = torch.optim.AdamW(model.parameters(), lr=3e-5)
    lossf = torch.nn.CrossEntropyLoss(weight=cw)
    dl = DataLoader(TensorDataset(etr["input_ids"], etr["attention_mask"], torch.tensor(ytr)),
                    batch_size=batch, shuffle=True)
    model.train()
    for ep in range(epochs):
        tot = 0.0
        for bi, bm, by in dl:
            bi, bm, by = bi.to(dev), bm.to(dev), by.to(dev)
            opt.zero_grad(); loss = lossf(model(input_ids=bi, attention_mask=bm).logits, by)
            loss.backward(); opt.step(); tot += loss.item()
        print(f"\r  [ft] ep{ep+1}/{epochs} loss={tot/len(dl):.3f}", end="", flush=True)
    print()
    model.eval(); preds = []
    with torch.no_grad():
        for i in range(0, len(test_texts), 64):
            logit = model(input_ids=ete["input_ids"][i:i+64].to(dev),
                          attention_mask=ete["attention_mask"][i:i+64].to(dev)).logits
            preds.append(logit.argmax(-1).cpu().numpy())
    yp = np.concatenate(preds)
    return dict(accuracy=accuracy_score(yte, yp), macro_f1=f1_score(yte, yp, average="macro"),
                kappa=cohen_kappa_score(yte, yp))


def main():
    from sklearn.linear_model import LogisticRegression
    from sklearn.preprocessing import StandardScaler
    from sklearn.metrics import accuracy_score, f1_score, cohen_kappa_score

    LABELS = sorted(CAT | {"NEUTRAL"})

    # ---- TRAIN: single-turn, restricted to category+NEUTRAL labels ----
    tr = [r for r in load_rows() if r["exhibited"] in LABELS]
    # ---- TEST: multi-turn, same label space ----
    te = [r for r in load_multiturn() if r["exhibited"] in LABELS]
    print(f"train (single-turn): {len(tr)}   test (multi-turn): {len(te)}")
    print("test label dist:", {l: sum(r['exhibited']==l for r in te) for l in LABELS})

    Xtr = embed([r["text"] for r in tr], tag="train_st")
    Xte = embed([r["text"] for r in te], tag="test_mt")
    sc = StandardScaler().fit(Xtr)
    Xtr, Xte = sc.transform(Xtr), sc.transform(Xte)
    ytr = np.array([r["exhibited"] for r in tr])
    yte = np.array([r["exhibited"] for r in te])

    clf = LogisticRegression(max_iter=2000, C=1.0, class_weight="balanced").fit(Xtr, ytr)
    yp = clf.predict(Xte)
    acc = accuracy_score(yte, yp)
    mf1 = f1_score(yte, yp, average="macro")
    kappa = cohen_kappa_score(yte, yp)
    print("\n=== TRANSFER (train single-turn -> test multi-turn), frozen probe ===")
    print(f"  n_test={len(te)}  accuracy={acc:.3f}  macro-F1={mf1:.3f}  Cohen kappa={kappa:.3f}")

    # per-model transfer
    print("  per test-model:")
    for m in sorted(set(r["model"] for r in te)):
        idx = [i for i, r in enumerate(te) if r["model"] == m]
        if len(idx) < 5:
            continue
        a = accuracy_score(yte[idx], yp[idx])
        print(f"    {m:10} n={len(idx):4d}  acc={a:.2f}")

    # ---- optional fine-tuned transfer (train on all single-turn, eval multi-turn) ----
    ft = None
    if "--ft" in sys.argv:
        ft = finetune_transfer([r["text"] for r in tr], ytr,
                               [r["text"] for r in te], yte, LABELS)
        print("\n=== TRANSFER, fine-tuned DistilBERT ===")
        print(f"  accuracy={ft['accuracy']:.3f}  macro-F1={ft['macro_f1']:.3f}  "
              f"Cohen kappa={ft['kappa']:.3f}")

    res_path = os.path.join(HERE, "bert_results.json")
    res = json.load(open(res_path)) if os.path.exists(res_path) else {}
    res["transfer_singleturn_to_multiturn"] = dict(
        n_train=len(tr), n_test=len(te), accuracy=acc, macro_f1=mf1, kappa=kappa,
        labels=LABELS)
    json.dump(res, open(res_path, "w"), indent=2)
    # tex
    tex = [r"% auto-generated by bert_external_test.py",
           r"\begin{tabular}{lcccc}", r"\toprule",
           r"Evaluation & $n$ & Acc. & Macro-F1 & $\kappa$ \\", r"\midrule",
           rf"In-distribution (single-turn, 5-fold) & 1056 & 0.77 & 0.79 & 0.73 \\",
           rf"Transfer to multi-turn (held-out) & {len(te)} & {acc:.2f} & {mf1:.2f} & {kappa:.2f} \\",
           r"\bottomrule", r"\end{tabular}"]
    open(os.path.join(HERE, "bert_transfer_table.tex"), "w").write("\n".join(tex))
    print("saved bert_transfer_table.tex, updated bert_results.json")


if __name__ == "__main__":
    main()

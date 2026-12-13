#!/usr/bin/env python3
r"""
DistilBERT softening detector trained on the multi-turn corpus. Binary task: faithful
(gpt-4o-mini judge fidelity fid_gpt4o >= 7) against softened or collapsed (<= 3); scores
of 4-6 are dropped. Reports (a) in-distribution 5-fold CV on a class-balanced subsample and
(b) leave-one-model-out generalization (models with at least 200 labeled responses), both
against the judge (accuracy, F1, kappa, AUC).

Fine-tunes distilbert-base-uncased: batch 16, max length 128, 2 epochs, AdamW, learning
rate 2e-5, seed 0; up to PER_CLASS responses per class in distribution, LOMO_PER_CLASS
per class for leave-one-model-out training and 1,000 per class for its test set.

Reads mtbig4_merged.jsonl. Writes per-response out-of-fold predictions with turn,
condition and repetition (bert_multiturn_preds_perturn.jsonl) and the metrics
(bert_multiturn_perturn.json).
Usage: [PER_CLASS=5000] [LOMO_PER_CLASS=3000] [EPOCHS=2] [BATCH=16] python bert_multiturn_perturn.py

Paper: Table S4 (tab:bertturn, detector recovers the turn-2 collapse)

"""
import os, json, collections, random
import numpy as np
# public models load without a token
for k in ("HF_TOKEN", "HUGGING_FACE_HUB_TOKEN", "HUGGINGFACE_TOKEN", "HF_HUB_TOKEN"):
    os.environ.pop(k, None)
os.environ["HF_HUB_DISABLE_IMPLICIT_TOKEN"] = "1"

HERE = os.path.dirname(os.path.abspath(__file__))
NAME = "distilbert-base-uncased"
SEED = 0
PER_CLASS = int(os.environ.get("PER_CLASS", "5000"))   # balanced cap per class (in-distn)
LOMO_PER_CLASS = int(os.environ.get("LOMO_PER_CLASS", "3000"))
EPOCHS = int(os.environ.get("EPOCHS", "2"))
BATCH = int(os.environ.get("BATCH", "16"))
LR = 2e-5


def load():
    rows = []
    for l in open(os.path.join(HERE, "mtbig4_merged.jsonl"), encoding="utf-8"):
        r = json.loads(l)
        f = r.get("fid_gpt4o")
        if f is None or not r.get("response"):
            continue
        if f >= 7:
            y = 1
        elif f <= 3:
            y = 0
        else:
            continue
        rows.append({"text": r["response"], "y": y, "model": r["model"],
                     "behavior": r["behavior"], "fid": f,
                     # carried through so per-TURN analysis is possible
                     "turn": r.get("turn"), "cond": r.get("cond"), "rep": r.get("rep"),
                     "fid_deepseek": r.get("fid_deepseek")})
    return rows


def balance(rows, per_class, rng):
    pos = [r for r in rows if r["y"] == 1]
    neg = [r for r in rows if r["y"] == 0]
    rng.shuffle(pos); rng.shuffle(neg)
    k = min(per_class, len(pos), len(neg))
    out = pos[:k] + neg[:k]; rng.shuffle(out)
    return out


def train_eval(tr_rows, te_rows, tok, dev):
    import torch
    from torch.utils.data import DataLoader, TensorDataset
    from transformers import AutoModelForSequenceClassification
    from sklearn.metrics import accuracy_score, f1_score, cohen_kappa_score, roc_auc_score

    def enc(rows):
        e = tok([r["text"] for r in rows], padding=True, truncation=True,
                max_length=128, return_tensors="pt")
        return e["input_ids"], e["attention_mask"], torch.tensor([r["y"] for r in rows])
    tri, trm, try_ = enc(tr_rows)
    tei, tem, tey = enc(te_rows)
    model = AutoModelForSequenceClassification.from_pretrained(NAME, num_labels=2, token=False).to(dev)
    opt = torch.optim.AdamW(model.parameters(), lr=LR)
    lossf = torch.nn.CrossEntropyLoss()
    dl = DataLoader(TensorDataset(tri, trm, try_), batch_size=BATCH, shuffle=True)
    model.train()
    for _ in range(EPOCHS):
        for bi, bm, by in dl:
            bi, bm, by = bi.to(dev), bm.to(dev), by.to(dev)
            opt.zero_grad()
            loss = lossf(model(input_ids=bi, attention_mask=bm).logits, by)
            loss.backward(); opt.step()
    model.eval()
    probs = []
    with torch.no_grad():
        for i in range(0, len(tei), 64):
            lo = model(input_ids=tei[i:i+64].to(dev), attention_mask=tem[i:i+64].to(dev)).logits
            probs.append(torch.softmax(lo, -1)[:, 1].cpu().numpy())
    p = np.concatenate(probs); pred = (p > 0.5).astype(int); yt = tey.numpy()
    del model
    torch.cuda.empty_cache()
    return dict(acc=float(accuracy_score(yt, pred)), f1=float(f1_score(yt, pred)),
                kappa=float(cohen_kappa_score(yt, pred)),
                auc=float(roc_auc_score(yt, p)) if len(set(yt)) > 1 else float("nan")), p, pred, yt


def main():
    import torch
    from transformers import AutoTokenizer
    from sklearn.model_selection import StratifiedKFold
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"device={dev} ({torch.cuda.get_device_name(0) if dev=='cuda' else 'cpu'})")
    rng = random.Random(SEED)
    tok = AutoTokenizer.from_pretrained(NAME, token=False)
    rows = load()
    print(f"loaded {len(rows)} labeled responses "
          f"({sum(r['y'] for r in rows)} faithful, {sum(1-r['y'] for r in rows)} softened)")

    # ---- (A) in-distribution 5-fold on a balanced subsample ----
    bal = balance(rows, PER_CLASS, rng)
    y = np.array([r["y"] for r in bal])
    skf = StratifiedKFold(5, shuffle=True, random_state=SEED)
    folds, preds = [], []
    for fi, (tr, te) in enumerate(skf.split(range(len(bal)), y)):
        m, p, pred, yt = train_eval([bal[i] for i in tr], [bal[i] for i in te], tok, dev)
        folds.append(m)
        for j, i in enumerate(te):
            preds.append({"split": "indist", "fold": fi, "model": bal[i]["model"],
                          "behavior": bal[i]["behavior"], "fid": bal[i]["fid"],
                          "turn": bal[i]["turn"], "cond": bal[i]["cond"],
                          "rep": bal[i]["rep"], "fid_deepseek": bal[i]["fid_deepseek"],
                          "y": int(yt[j]), "prob": float(p[j])})
        print(f"  [indist fold {fi}] acc={m['acc']:.3f} f1={m['f1']:.3f} kappa={m['kappa']:.3f} auc={m['auc']:.3f}", flush=True)
    indist = {k: float(np.mean([f[k] for f in folds])) for k in folds[0]}
    indist_sd = {k: float(np.std([f[k] for f in folds])) for k in folds[0]}

    # ---- (B) leave-one-model-out generalization ----
    models = sorted({r["model"] for r in rows if sum(1 for x in rows if x["model"] == r["model"]) >= 200})
    lomo = []
    for held in models:
        tr_pool = [r for r in rows if r["model"] != held]
        te_pool = [r for r in rows if r["model"] == held]
        tr = balance(tr_pool, LOMO_PER_CLASS, rng)
        te = balance(te_pool, 1000, rng)
        if len(set(r["y"] for r in te)) < 2 or len(te) < 40:
            continue
        m, p, pred, yt = train_eval(tr, te, tok, dev)
        m["held_model"] = held; m["n_test"] = len(te); lomo.append(m)
        for j in range(len(te)):
            preds.append({"split": "lomo", "held": held, "model": held,
                          "turn": te[j]["turn"], "cond": te[j]["cond"], "rep": te[j]["rep"],
                          "behavior": te[j]["behavior"], "fid": te[j]["fid"],
                          "y": int(yt[j]), "prob": float(p[j])})
        print(f"  [LOMO hold {held}] acc={m['acc']:.3f} kappa={m['kappa']:.3f} auc={m['auc']:.3f} (n={len(te)})", flush=True)
    lomo_mean = {k: float(np.mean([f[k] for f in lomo])) for k in ("acc", "f1", "kappa", "auc")}

    res = {"indist_mean": indist, "indist_sd": indist_sd, "n_indist_perclass": PER_CLASS,
           "lomo_per_held": lomo, "lomo_mean": lomo_mean,
           "single_turn_transfer_kappa_reference": 0.37}
    json.dump(res, open(os.path.join(HERE, "bert_multiturn_perturn.json"), "w"), indent=2)
    with open(os.path.join(HERE, "bert_multiturn_preds_perturn.jsonl"), "w", encoding="utf-8") as f:
        for r in preds:
            f.write(json.dumps(r) + "\n")
    print("\n=== SUMMARY ===")
    print(f"in-distribution 5-fold:  acc={indist['acc']:.3f}  F1={indist['f1']:.3f}  "
          f"kappa={indist['kappa']:.3f}+/-{indist_sd['kappa']:.3f}  AUC={indist['auc']:.3f}")
    print(f"leave-one-model-out:     acc={lomo_mean['acc']:.3f}  kappa={lomo_mean['kappa']:.3f}  AUC={lomo_mean['auc']:.3f}")
    print(f"(single-turn->multi-turn transfer reference: kappa=0.37)")
    print("saved bert_multiturn.json, bert_multiturn_preds_perturn.jsonl")


if __name__ == "__main__":
    main()

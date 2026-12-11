#!/usr/bin/env python3
r"""Transfer of the single-turn DistilBERT category probe to multi-turn responses.

Same method as bert_external_test.py: train on the single-turn corpus (out/all6.jsonl
plus the modifier responses, read by bert_analysis.load_rows) restricted to categories
B-G + NEUTRAL, test on the held-out multi-turn responses of out_mt/ and out_mt2/
labelled with the judge's exhibited category. Reports accuracy / macro-F1 / Cohen kappa
for the frozen-embedding probe and for fine-tuned DistilBERT (4 epochs, lr 3e-5,
batch 16, torch.manual_seed(0)), overall and per test model. The training rows are
taken in the fixed order of ordered_rows(), the same order as bert_singleturn.py.

Writes into paper_results/bert_transfer/:
  preds.jsonl      one row per test response: model, cond, turn, text, judge label, frozen + fine-tuned prediction
  preds.csv        the same, merged clean CSV
  results.json     metrics per classifier, overall and per test model
  bert_emb_cache_train_st.npz, bert_emb_cache_test_mt.npz   embedding caches

Paper: Table S5 (tab:bert), "Transfer to multi-turn" row
"""
import collections, csv, json, os
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, "paper_results", "bert_transfer")
TEST_FILES = ["out_mt/results.jsonl", "out_mt2/results.jsonl"]
LABELS = sorted({"B", "C", "D", "E", "F", "G", "NEUTRAL"})


def ordered_rows(rows):
    """Training rows in a fixed order: the category responses of gpt-4o-mini, gpt-5.4-mini,
    grok-4.3 and the two Qwen models, the modifier responses, then the gemini-2.5-flash
    category responses. The fine-tuning shuffle is seeded, so this order and the seed
    determine the fine-tuned numbers."""
    last = lambda r: r["kind"] == "category" and r["model"] == "gemini"
    return [r for r in rows if not last(r)] + [r for r in rows if last(r)]


def load_mt(files):
    rows = []
    for fn in files:
        for l in open(os.path.join(HERE, fn), encoding="utf-8"):
            r = json.loads(l)
            resp = (r.get("response") or "").strip()
            if not resp:
                continue
            exh = str(r.get("matched") or "NEUTRAL").upper()
            if exh in ("NONE", "REFUSED", ""):
                exh = "NEUTRAL"
            rows.append(dict(text=resp, exhibited=exh, model=r.get("model", "?"), cond=r.get("cond"),
                             category=r.get("category"), turn=r.get("turn"), rep=r.get("rep"), source=fn))
    return rows


def ft_predict(train_texts, ytr_str, test_texts, labels, epochs=4, batch=16):
    """bert_external_test.finetune_transfer, seeded, returning the predictions too."""
    import torch
    from torch.utils.data import DataLoader, TensorDataset
    from transformers import AutoTokenizer, AutoModelForSequenceClassification
    torch.manual_seed(0); np.random.seed(0)
    lab2i = {l: i for i, l in enumerate(labels)}; K = len(labels)
    ytr = np.array([lab2i[v] for v in ytr_str])
    tok = AutoTokenizer.from_pretrained("distilbert-base-uncased", token=False)
    etr = tok(train_texts, padding=True, truncation=True, max_length=128, return_tensors="pt")
    ete = tok(test_texts, padding=True, truncation=True, max_length=128, return_tensors="pt")
    cnt = collections.Counter(ytr_str)
    freq = np.array([cnt[l] for l in labels], float); freq[freq == 0] = 1
    cw = torch.tensor(freq.sum() / (K * freq), dtype=torch.float32)
    model = AutoModelForSequenceClassification.from_pretrained("distilbert-base-uncased", num_labels=K, token=False)
    opt = torch.optim.AdamW(model.parameters(), lr=3e-5)
    lossf = torch.nn.CrossEntropyLoss(weight=cw)
    dl = DataLoader(TensorDataset(etr["input_ids"], etr["attention_mask"], torch.tensor(ytr)), batch_size=batch, shuffle=True)
    model.train()
    for ep in range(epochs):
        tot = 0.0
        for bi, bm, by in dl:
            opt.zero_grad(); loss = lossf(model(input_ids=bi, attention_mask=bm).logits, by)
            loss.backward(); opt.step(); tot += loss.item()
        print(f"  [ft] ep{ep+1}/{epochs} loss={tot/len(dl):.3f}", flush=True)
    model.eval(); preds = []
    with torch.no_grad():
        for i in range(0, len(test_texts), 64):
            preds.append(model(input_ids=ete["input_ids"][i:i+64], attention_mask=ete["attention_mask"][i:i+64]).logits.argmax(-1).numpy())
    return [labels[i] for i in np.concatenate(preds)]


def metrics(y, p):
    from sklearn.metrics import accuracy_score, f1_score, cohen_kappa_score
    return dict(n=len(y), accuracy=round(accuracy_score(y, p), 4), macro_f1=round(f1_score(y, p, average="macro"), 4),
                kappa=round(cohen_kappa_score(y, p), 4))


def main():
    import bert_analysis as BA
    from sklearn.linear_model import LogisticRegression
    from sklearn.preprocessing import StandardScaler
    os.makedirs(OUT, exist_ok=True)
    tr = [r for r in ordered_rows(BA.load_rows()) if r["exhibited"] in LABELS]
    te = [r for r in load_mt(TEST_FILES) if r["exhibited"] in LABELS]
    print(f"train {len(tr)} single-turn, test {len(te)} multi-turn from {TEST_FILES}", flush=True)
    BA.HERE = OUT                           # embedding caches go to the output folder
    Xtr = BA.embed([r["text"] for r in tr], tag="train_st"); Xte = BA.embed([r["text"] for r in te], tag="test_mt")
    sc = StandardScaler().fit(Xtr)
    clf = LogisticRegression(max_iter=2000, C=1.0, class_weight="balanced").fit(sc.transform(Xtr), [r["exhibited"] for r in tr])
    p_frozen = list(clf.predict(sc.transform(Xte)))
    p_ft = ft_predict([r["text"] for r in tr], [r["exhibited"] for r in tr], [r["text"] for r in te], LABELS)
    y = [r["exhibited"] for r in te]
    res = {"test_files": TEST_FILES, "n_train": len(tr), "labels": LABELS,
           "frozen": metrics(y, p_frozen), "finetuned": metrics(y, p_ft), "per_model": {}}
    for m in sorted({r["model"] for r in te}):
        idx = [i for i, r in enumerate(te) if r["model"] == m]
        res["per_model"][m] = {"frozen": metrics([y[i] for i in idx], [p_frozen[i] for i in idx]),
                               "finetuned": metrics([y[i] for i in idx], [p_ft[i] for i in idx])}
    with open(os.path.join(OUT, "preds.jsonl"), "w", encoding="utf-8") as f, \
         open(os.path.join(OUT, "preds.csv"), "w", newline="", encoding="utf-8-sig") as g:
        w = csv.writer(g); w.writerow(["source", "model", "cond", "category", "rep", "turn", "judge_exhibited", "pred_frozen", "pred_finetuned", "text"])
        for r, a, b in zip(te, p_frozen, p_ft):
            f.write(json.dumps(dict(r, pred_frozen=a, pred_finetuned=b), ensure_ascii=False) + "\n")
            w.writerow([r["source"], r["model"], r["cond"], r["category"], r["rep"], r["turn"], r["exhibited"], a, b, r["text"]])
    json.dump(res, open(os.path.join(OUT, "results.json"), "w"), indent=1)
    a, b = res["frozen"], res["finetuned"]
    print(f"\nfrozen     acc {a['accuracy']:.2f}  F1 {a['macro_f1']:.2f}  kappa {a['kappa']:.2f}  (n={a['n']})")
    print(f"fine-tuned acc {b['accuracy']:.2f}  F1 {b['macro_f1']:.2f}  kappa {b['kappa']:.2f}")


if __name__ == "__main__":
    main()

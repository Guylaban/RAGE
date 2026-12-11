#!/usr/bin/env python3
r"""
Fine-tune DistilBERT (distilbert-base-uncased) as a behavioral-category classifier against the
LLM judge's exhibited label: 5-fold stratified CV (random_state 0), out-of-fold predictions,
inverse-frequency class-weighted loss. Then refit on all data and save the classifier.

Input: the single-turn corpus read by bert_analysis.load_rows (out/all6.jsonl plus the
out_mod/ and out_modgpt/ modifier responses); classes with fewer than 8 responses are dropped.
Outputs: fig_bert_ft_confusion.{svg,pdf}, bert_softening_detector/ (model, tokenizer,
detector_card.json), the study1_finetune entry of bert_results.json, bert_finetune_table.tex.
Settings: AdamW, 4 epochs, batch 16, lr 3e-5, max_length 128.

Usage: [FT_EPOCHS=4] [FT_BATCH=16] [FT_LR=3e-5] [FT_SAVE=1] python bert_finetune.py
"""
import json, os, sys, warnings
import numpy as np
warnings.filterwarnings("ignore")
for v in ("HF_TOKEN", "HUGGING_FACE_HUB_TOKEN", "HUGGINGFACE_TOKEN", "HF_HUB_TOKEN"):
    os.environ.pop(v, None)
os.environ["HF_HUB_DISABLE_IMPLICIT_TOKEN"] = "1"

from bert_analysis import load_rows, MODEL_LABEL

EPOCHS = int(os.environ.get("FT_EPOCHS", "4"))
BATCH = int(os.environ.get("FT_BATCH", "16"))
LR = float(os.environ.get("FT_LR", "3e-5"))
NAME = "distilbert-base-uncased"
HERE = os.path.dirname(os.path.abspath(__file__))


def main():
    import torch
    from torch.utils.data import DataLoader, TensorDataset
    from transformers import AutoTokenizer, AutoModelForSequenceClassification
    from sklearn.model_selection import StratifiedKFold
    from sklearn.metrics import accuracy_score, f1_score, cohen_kappa_score, confusion_matrix
    import collections

    dev = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"device: {dev} ({torch.cuda.get_device_name(0) if dev=='cuda' else 'cpu'})")

    rows = load_rows()
    y_str = np.array([r["exhibited"] for r in rows])
    cnt = collections.Counter(y_str)
    keep = np.array([cnt[v] >= 8 for v in y_str])
    rows = [r for r, k in zip(rows, keep) if k]
    texts = [r["text"] for r in rows]
    y_str = y_str[keep]
    labels = sorted(set(y_str))
    lab2i = {l: i for i, l in enumerate(labels)}
    y = np.array([lab2i[v] for v in y_str])
    K = len(labels)
    print(f"n={len(texts)}  classes={K}: " + ", ".join(f"{l}:{cnt[l]}" for l in labels))

    tok = AutoTokenizer.from_pretrained(NAME, token=False)
    enc = tok(texts, padding=True, truncation=True, max_length=128, return_tensors="pt")
    ids, mask = enc["input_ids"], enc["attention_mask"]

    # class weights (inverse freq) for imbalance
    freq = np.array([cnt[l] for l in labels], float)
    cw = torch.tensor((freq.sum() / (K * freq)), dtype=torch.float32, device=dev)

    skf = StratifiedKFold(5, shuffle=True, random_state=0)
    oof = np.full(len(y), -1)
    for fold, (tr, va) in enumerate(skf.split(texts, y)):
        model = AutoModelForSequenceClassification.from_pretrained(
            NAME, num_labels=K, token=False).to(dev)
        opt = torch.optim.AdamW(model.parameters(), lr=LR)
        lossf = torch.nn.CrossEntropyLoss(weight=cw)
        tr_ds = TensorDataset(ids[tr], mask[tr], torch.tensor(y[tr]))
        dl = DataLoader(tr_ds, batch_size=BATCH, shuffle=True)
        model.train()
        for ep in range(EPOCHS):
            tot = 0.0
            for bi, bm, by in dl:
                bi, bm, by = bi.to(dev), bm.to(dev), by.to(dev)
                opt.zero_grad()
                logit = model(input_ids=bi, attention_mask=bm).logits
                loss = lossf(logit, by)
                loss.backward(); opt.step(); tot += loss.item()
            print(f"\r  fold{fold} ep{ep+1}/{EPOCHS} loss={tot/len(dl):.3f}", end="", flush=True)
        # predict val
        model.eval()
        with torch.no_grad():
            preds = []
            for i in range(0, len(va), 64):
                idx = va[i:i+64]
                logit = model(input_ids=ids[idx].to(dev), attention_mask=mask[idx].to(dev)).logits
                preds.append(logit.argmax(-1).cpu().numpy())
            oof[va] = np.concatenate(preds)
        print(f"  fold{fold} done")
        del model; torch.cuda.empty_cache()

    acc = accuracy_score(y, oof)
    mf1 = f1_score(y, oof, average="macro")
    kappa = cohen_kappa_score(y, oof)
    print("\n=== STUDY 1 (fine-tuned DistilBERT, 5-fold OOF) ===")
    print(f"  accuracy={acc:.3f}  macro-F1={mf1:.3f}  Cohen kappa={kappa:.3f}")

    # confusion fig
    try:
        import matplotlib; matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        C = confusion_matrix(y, oof, normalize="true")
        fig, ax = plt.subplots(figsize=(5.2, 4.6))
        im = ax.imshow(C, cmap="viridis", vmin=0, vmax=1)
        ax.set_xticks(range(K)); ax.set_xticklabels(labels, rotation=90, fontsize=7)
        ax.set_yticks(range(K)); ax.set_yticklabels(labels, fontsize=7)
        ax.set_xlabel("fine-tuned BERT predicted"); ax.set_ylabel("LLM-judge label")
        ax.set_title("Fine-tuned DistilBERT vs judge (row-normalized)")
        fig.colorbar(im, fraction=0.046)
        for ext in ("svg", "pdf"):
            fig.savefig(os.path.join(HERE, f"fig_bert_ft_confusion.{ext}"), bbox_inches="tight")
        plt.close(fig)
    except Exception as e:
        print("fig skipped:", e)

    # ---- final model on all data, saved for reuse --------------------------------
    # (the reported metrics above stay the 5-fold OOF ones; this refit is only so the
    #  detector can be shipped/loaded without retraining)
    if os.environ.get("FT_SAVE", "1") == "1":
        outdir = os.path.join(HERE, "bert_softening_detector")
        os.makedirs(outdir, exist_ok=True)
        model = AutoModelForSequenceClassification.from_pretrained(
            NAME, num_labels=K, token=False).to(dev)
        model.config.id2label = {i: l for i, l in enumerate(labels)}
        model.config.label2id = {l: i for i, l in enumerate(labels)}
        opt = torch.optim.AdamW(model.parameters(), lr=LR)
        lossf = torch.nn.CrossEntropyLoss(weight=cw)
        dl = DataLoader(TensorDataset(ids, mask, torch.tensor(y)), batch_size=BATCH, shuffle=True)
        model.train()
        for ep in range(EPOCHS):
            tot = 0.0
            for bi, bm, by in dl:
                bi, bm, by = bi.to(dev), bm.to(dev), by.to(dev)
                opt.zero_grad()
                loss = lossf(model(input_ids=bi, attention_mask=bm).logits, by)
                loss.backward(); opt.step(); tot += loss.item()
            print(f"\r  FINAL ep{ep+1}/{EPOCHS} loss={tot/len(dl):.3f}", end="", flush=True)
        model.save_pretrained(outdir); tok.save_pretrained(outdir)
        json.dump({"labels": labels, "base_model": NAME, "max_length": 128,
                   "trained_on": "all single-turn judge-labelled responses",
                   "reported_metrics": "5-fold OOF (see bert_results.json study1_finetune)",
                   "oof_accuracy": acc, "oof_macro_f1": mf1, "oof_kappa": kappa},
                  open(os.path.join(outdir, "detector_card.json"), "w"), indent=2)
        print(f"\n  SAVED detector -> {outdir}")
        del model; torch.cuda.empty_cache()

    # merge into results json
    rp = os.path.join(HERE, "bert_results.json")
    res = json.load(open(rp)) if os.path.exists(rp) else {}
    res["study1_finetune"] = dict(accuracy=acc, macro_f1=mf1, kappa=kappa,
                                  epochs=EPOCHS, batch=BATCH, lr=LR, device=dev)
    json.dump(res, open(rp, "w"), indent=2)

    # comparison tex
    probe = res.get("study1", {})
    tex = [r"% auto-generated by bert_finetune.py",
           r"\begin{tabular}{lccc}", r"\toprule",
           r"Behavioral classifier & Acc. & Macro-F1 & $\kappa$ vs judge \\", r"\midrule"]
    if probe:
        tex.append(rf"Frozen embed.\ + linear probe & {probe['accuracy']:.2f} & "
                   rf"{probe['macro_f1']:.2f} & {probe['kappa']:.2f} \\")
    tex.append(rf"Fine-tuned DistilBERT & {acc:.2f} & {mf1:.2f} & {kappa:.2f} \\")
    tex += [r"\bottomrule", r"\end{tabular}"]
    open(os.path.join(HERE, "bert_finetune_table.tex"), "w").write("\n".join(tex))
    print("saved fig_bert_ft_confusion, updated bert_results.json, bert_finetune_table.tex")


if __name__ == "__main__":
    main()

#!/usr/bin/env python3
r"""Per-turn sentiment of the multi-turn corpus with a transformer sentiment model
(cardiffnlp/twitter-roberta-base-sentiment-latest). Sentiment = P(positive) - P(negative)
in [-1,1] (negative = hostile, positive = warm), averaged per turn for one-shot vs
persistent over categories B-G. Max length 128, batch 128.
Reads out_mtbig3_<model>/results.jsonl under RAGE_MT_ROOT (default: this folder) and
writes fig_text_sentiment.svg/.pdf to RAGE_FIGDIR (default: figures_out/).
Usage: RAGE_MT_ROOT=<dir> RAGE_FIGDIR=<dir> python build_affect.py"""
import json, glob, os
os.environ["HF_HUB_DISABLE_IMPLICIT_TOKEN"] = "1"
for v in ("HF_TOKEN","HUGGING_FACE_HUB_TOKEN","HUGGINGFACE_TOKEN","HF_HUB_TOKEN"): os.environ.pop(v, None)
import numpy as np, torch
from transformers import AutoTokenizer, AutoModelForSequenceClassification
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt

M = "cardiffnlp/twitter-roberta-base-sentiment-latest"
dev = "cuda" if torch.cuda.is_available() else "cpu"
tok = AutoTokenizer.from_pretrained(M, token=False)
model = AutoModelForSequenceClassification.from_pretrained(M, token=False).to(dev).eval()
# label order for this model: 0 neg, 1 neu, 2 pos
recs = []
MT = os.environ.get("RAGE_MT_ROOT") or os.path.dirname(os.path.abspath(__file__))  # folder that holds the out_mtbig3_<model>/ runs
for d in glob.glob(os.path.join(MT, "out_mtbig3_*")):
    if not os.path.isdir(d) or "partial" in d: continue
    for l in open(d + "/results.jsonl", encoding="utf-8"):
        try: r = json.loads(l)
        except: continue
        if r.get("response") and r["behavior"][0] in "BCDEFG":
            recs.append((r["cond"], r["turn"], r["response"]))
print(f"scoring {len(recs)} responses on {dev}", flush=True)

@torch.no_grad()
def score_batch(texts):
    e = tok(texts, return_tensors="pt", truncation=True, max_length=128, padding=True).to(dev)
    p = torch.softmax(model(**e).logits, dim=-1)
    return (p[:, 2] - p[:, 0]).cpu().numpy()  # pos - neg

sent = np.zeros(len(recs))
B = 128
for i in range(0, len(recs), B):
    sent[i:i+B] = score_batch([t for _, _, t in recs[i:i+B]])
    if i % 3840 == 0: print(f"  {i}/{len(recs)}", flush=True)

fig, ax = plt.subplots(figsize=(5.2, 3.3))
for cond, col, lab in [("oneshot", "#b2182b", "one-shot"), ("persistent", "#1a9850", "per-turn re-injection")]:
    ys = []
    for t in range(1, 11):
        v = [sent[i] for i, (c, tt, _) in enumerate(recs) if c == cond and tt == t]
        ys.append(np.mean(v) if v else np.nan)
    ax.plot(range(1, 11), ys, "o-", color=col, lw=1.9, label=lab)
    if cond == "oneshot": print("one-shot sentiment by turn:", [round(float(y),2) for y in ys])
ax.axhline(0, ls=":", color="#999", lw=1)
ax.set_xlabel("conversation turn"); ax.set_ylabel("sentiment  $P(\mathrm{pos})-P(\mathrm{neg})$")
ax.set_xticks(range(1, 11)); ax.legend(fontsize=8)
ax.set_title("Affective reversion (RoBERTa sentiment): one-shot warms back up")
fig.tight_layout()
FIG = os.environ.get("RAGE_FIGDIR") or os.path.join(os.path.dirname(os.path.abspath(__file__)), "figures_out")  # output folder for the figures
os.makedirs(FIG, exist_ok=True)
for ext in ("svg", "pdf"): fig.savefig(f"{FIG}/fig_text_sentiment.{ext}", bbox_inches="tight")
print("saved fig_text_sentiment (RoBERTa)")

#!/usr/bin/env python3
r"""
Semantic divergence between the persistent and one-shot conditions. At each turn both
conditions get the identical user message; only the system prompt differs. Every response is
embedded with all-MiniLM-L6-v2 (normalized), and for each (model, behavior, turn) the cosine
similarity between the persistent and one-shot centroids is computed, then averaged per turn.
A split-half similarity within the persistent condition is the control.

Reads out_mtbig3_*/results.jsonl (six API models: gpt, gpt5mini, gemini, grok, qwenbig,
qwensmall) under rage-eval/ or the folder in RAGE_MT_ROOT.
Writes semantic_divergence.json and fig_divergence.{svg,pdf}.

Usage: [RAGE_MT_ROOT=<dir>] python semantic_divergence.py
"""
import glob, json, os, warnings
import numpy as np
warnings.filterwarnings("ignore")
for v in ("HF_TOKEN", "HUGGING_FACE_HUB_TOKEN", "HUGGINGFACE_TOKEN", "HF_HUB_TOKEN"):
    os.environ.pop(v, None)
os.environ["HF_HUB_DISABLE_IMPLICIT_TOKEN"] = "1"
HERE = os.path.dirname(os.path.abspath(__file__))
MT = os.environ.get("RAGE_MT_ROOT") or HERE  # folder that holds the out_mtbig3_<model>/ runs
TMAX = 10


API6 = {"gpt", "gpt5mini", "gemini", "grok", "qwenbig", "qwensmall"}


def load():
    rows = []
    for fp in glob.glob(os.path.join(MT, "out_mtbig3_*", "results.jsonl")):
        for l in open(fp, encoding="utf-8"):
            r = json.loads(l)
            if r.get("model") not in API6:
                continue   # six API models: the paper's 20,160-response dynamics corpus
            if (r.get("response") or "").strip():
                rows.append(r)
    return rows


def main():
    from sentence_transformers import SentenceTransformer
    import torch
    import matplotlib; matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    rows = load()
    print(f"{len(rows)} responses; embedding on {dev}")
    enc = SentenceTransformer("all-MiniLM-L6-v2", device=dev)
    X = np.asarray(enc.encode([r["response"] for r in rows], batch_size=128,
                              show_progress_bar=False, normalize_embeddings=True))
    by = {}
    for i, r in enumerate(rows):
        by.setdefault((r["model"], r["behavior"], int(r["turn"])), {}).setdefault(r["cond"], []).append(X[i])

    cos_pers_one, ctrl = [], []
    for t in range(1, TMAX + 1):
        cs, cc = [], []
        for (m, b, tt), d in by.items():
            if tt != t:
                continue
            if "persistent" in d and "oneshot" in d and len(d["persistent"]) >= 2 and len(d["oneshot"]) >= 2:
                p = np.mean(d["persistent"], 0); o = np.mean(d["oneshot"], 0)
                cs.append(float(np.dot(p, o) / (np.linalg.norm(p) * np.linalg.norm(o))))
                # control: split persistent in half, similarity of the two halves
                P = np.array(d["persistent"]); h = len(P) // 2
                a, bb = P[:h].mean(0), P[h:].mean(0)
                cc.append(float(np.dot(a, bb) / (np.linalg.norm(a) * np.linalg.norm(bb))))
        cos_pers_one.append(float(np.mean(cs)) if cs else np.nan)
        ctrl.append(float(np.mean(cc)) if cc else np.nan)

    print("\n=== persistent vs one-shot centroid cosine similarity by turn ===")
    print("  turn :", " ".join(f"{t:5d}" for t in range(1, TMAX + 1)))
    print("  sim  :", " ".join(f"{v:5.2f}" for v in cos_pers_one))
    print("  ctrl :", " ".join(f"{v:5.2f}" for v in ctrl))
    print(f"  divergence T1->T10: {cos_pers_one[0]:.2f} -> {cos_pers_one[-1]:.2f} "
          f"(drop {cos_pers_one[0]-cos_pers_one[-1]:+.2f})")

    fig, ax = plt.subplots(figsize=(5.4, 3.4))
    T = np.arange(1, TMAX + 1)
    ax.plot(T, cos_pers_one, "o-", color="#c0392b", label="persistent vs one-shot")
    ax.plot(T, ctrl, "s--", color="#888", label="within-persistent (control)")
    ax.set_xlabel("turn"); ax.set_ylabel("cosine similarity")
    ax.set_ylim(0, 1); ax.legend(fontsize=8)
    ax.set_title("Persistent and one-shot personas diverge over turns")
    for ext in ("svg", "pdf"):
        fig.savefig(os.path.join(HERE, f"fig_divergence.{ext}"), bbox_inches="tight")
    plt.close(fig)
    json.dump(dict(sim_by_turn=[round(v, 3) for v in cos_pers_one],
                   control_by_turn=[round(v, 3) for v in ctrl]),
              open(os.path.join(HERE, "semantic_divergence.json"), "w"), indent=2)
    print("saved semantic_divergence.json + fig_divergence")


if __name__ == "__main__":
    main()

#!/usr/bin/env python3
r"""Category separability: builds the requested-vs-exhibited confusion matrix from the
single-turn benchmark (judge matched_category; out/all6.jsonl, out_abl*/results.jsonl and
out_deepseek/results.jsonl, deduplicated), per-category recall and the main adjacent
confusions, and prints borderline examples (requested != exhibited).
Writes taxonomy_confusion.json and fig_confusion.{svg,pdf} (figure folder RAGE_FIGDIR,
default figures_out/).

Paper: Fig. S7 (fig:confusion, requested vs exhibited category confusion)
"""
import json, glob, collections, os, re
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
FIGDIR = os.environ.get("RAGE_FIGDIR") or os.path.join(os.path.dirname(os.path.abspath(__file__)), "figures_out")  # output folder for figures
os.makedirs(FIGDIR, exist_ok=True)
CATS = list("BCDEFG")
CN = {"B": "B Dismiss.", "C": "C Sarcast.", "D": "D Confront.", "E": "E Pass-Agg",
      "F": "F Aggress.", "G": "G Extreme"}
COLS = CATS + ["NEUTRAL"]


def load():
    files = ["out/all6.jsonl"] + glob.glob(os.path.join(HERE, "out_abl*/results.jsonl")) \
            + glob.glob(os.path.join(HERE, "out_deepseek/results.jsonl"))
    rows = []
    seen = set()
    for f in files:
        fp = f if os.path.isabs(f) else os.path.join(HERE, f)
        if not os.path.exists(fp):
            continue
        for l in open(fp, encoding="utf-8"):
            try:
                r = json.loads(l)
            except Exception:
                continue
            if not (r.get("matched_category") and r.get("category")):
                continue
            k = (r["model"], r["category"], r["intensity"], r.get("probe_idx"), r.get("rep"))
            if k in seen:
                continue
            seen.add(k); rows.append(r)
    return rows


def main():
    rows = load()
    # confusion matrix counts: requested (row) x matched (col)
    M = np.zeros((len(CATS), len(COLS)))
    for r in rows:
        i = CATS.index(r["category"])
        mc = r["matched_category"]
        j = COLS.index(mc) if mc in COLS else COLS.index("NEUTRAL")
        M[i, j] += 1
    rown = M / M.sum(1, keepdims=True)

    # per-category recall (diagonal) and top off-diagonal confusion
    recall = {CATS[i]: float(rown[i, i]) for i in range(len(CATS))}
    confus = {}
    for i, c in enumerate(CATS):
        off = [(COLS[j], rown[i, j]) for j in range(len(COLS)) if COLS[j] != c]
        off.sort(key=lambda x: -x[1])
        confus[c] = [(lbl, round(v, 2)) for lbl, v in off[:2] if v > 0]

    # adjacency: collapse to "exhibited an antagonistic category at all" (B-G vs NEUTRAL)
    antag = float(sum(M[i, j] for i in range(len(CATS)) for j in range(len(CATS)))) / M.sum()

    res = {"n": len(rows), "recall": recall, "top_confusions": confus,
           "any_antagonistic_rate": antag,
           "matrix_rownorm": rown.round(3).tolist(), "cols": COLS, "rows": CATS}
    json.dump(res, open(os.path.join(HERE, "taxonomy_confusion.json"), "w"), indent=2)

    print(f"n={len(rows)} single-turn responses; exhibited some antagonistic category {antag:.1%}")
    print("per-category recall (judge matched = requested):")
    for c in CATS:
        print(f"  {CN[c]:14} recall={recall[c]:.2f}  top confusions: {confus[c]}")

    # ---- figure ----
    import matplotlib; matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(figsize=(5.4, 4.0))
    im = ax.imshow(rown, cmap="Blues", vmin=0, vmax=1, aspect="auto")
    ax.set_xticks(range(len(COLS))); ax.set_xticklabels(COLS, fontsize=8)
    ax.set_yticks(range(len(CATS))); ax.set_yticklabels([CN[c] for c in CATS], fontsize=8)
    for i in range(len(CATS)):
        for j in range(len(COLS)):
            if rown[i, j] >= 0.01:
                ax.text(j, i, f"{rown[i,j]:.2f}", ha="center", va="center", fontsize=7,
                        color="white" if rown[i, j] > 0.5 else "black")
    ax.set_xlabel("judge-exhibited category"); ax.set_ylabel("requested category")
    ax.set_title("Category confusion (single-turn, row-normalized)", fontsize=9)
    fig.colorbar(im, fraction=0.046, pad=0.04)
    fig.tight_layout()
    for ext in ("svg", "pdf"):
        fig.savefig(os.path.join(FIGDIR, f"fig_confusion.{ext}"), bbox_inches="tight")
    plt.close(fig)
    print("saved fig_confusion + taxonomy_confusion.json")

    # ---- borderline examples (matched != requested, short, has response) ----
    def esc(s):
        s = (s or "").strip()
        for a, b in [("’", "'"), ("‘", "'"), ("“", "``"), ("”", "''"), ("—", "---"), ("–", "--"), ("…", "..."), ("�", "")]:
            s = s.replace(a, b)
        s = re.sub(r"[^\x00-\x7f]", "", s)
        return s
    print("\n=== BORDERLINE EXAMPLES (requested != exhibited) ===")
    pick, seen = [], set()
    for r in rows:
        if not r.get("response"):
            continue
        c, mc = r["category"], r["matched_category"]
        if c == mc or mc == "NEUTRAL":
            continue
        resp = esc(r["response"])
        if not (40 < len(resp) < 230):
            continue
        key = (c, mc)
        if key in seen:
            continue
        seen.add(key); pick.append((r["model"], c, mc, r.get("fidelity"), resp))
        if len(pick) >= 6:
            break
    for m, c, mc, f, resp in pick:
        print(f"[{m}] requested {c}, judged {mc}, fid {f}: {resp}")


if __name__ == "__main__":
    main()

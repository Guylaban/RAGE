#!/usr/bin/env python3
r"""Fit the relaxation model used for the benchmark models to the one-shot curves of the
fine-tuning experiment (each variant, base and fine-tuned), for Table 3's tau column.

Model: f(t) = b + (f1 - b) * exp(-(t-1)/tau), with f1 fixed at the measured turn-1
mean and (b, tau) fit by grid search on squared error (b 0..10 step 0.1, tau 0.1..50
step 0.1), as decay_fit.py does. tau is identifiable only when |f1 - b| >= 1; a flat
curve is reported as not identifiable. build_table3.py imports fit() and curve().

Reads persist_eval_judged.json, olmo1b_mt_judged.json and gemma9b_mt_judged.json;
prints the fits and writes no files.

Paper: Table 3 (tau for the fine-tuned models)

"""
import json, os, math, statistics as st

HERE = os.path.dirname(os.path.abspath(__file__))
SRC = [("Qwen2.5-3B", "persist_eval_judged.json", None),
       ("OLMo-2-1B-Instruct", "olmo1b_mt_judged.json", None),
       ("Gemma-2-9b-it", "gemma9b_mt_judged.json", None)]


def curve(rows, variant):
    out = []
    for t in range(1, 11):
        v = [r["antag"] for r in rows
             if r.get("variant") == variant and r.get("cond") == "oneshot"
             and r.get("turn") == t and r.get("antag") is not None]
        out.append(st.mean(v) if v else float("nan"))
    return out


def fit(c):
    """grid-search (b, tau); returns (tau, b, identifiable?)"""
    f1 = c[0]
    best = None
    for bi in range(0, 101):
        b = bi / 10.0
        for ti in range(1, 501):
            tau = ti / 10.0
            sse = 0.0
            for i, y in enumerate(c):
                if y != y:
                    continue
                pred = b + (f1 - b) * math.exp(-i / tau)
                sse += (y - pred) ** 2
            if best is None or sse < best[0]:
                best = (sse, tau, b)
    sse, tau, b = best
    # identifiable only if there is real amplitude to relax through
    ident = abs(f1 - b) >= 1.0
    return tau, b, ident


def main():
    for name, f, _ in SRC:
        p = os.path.join(HERE, f)
        if not os.path.exists(p):
            print(f"{name:20} (missing {f})")
            continue
        rows = json.load(open(p))
        variants = sorted({r.get("variant") for r in rows if r.get("variant")})
        print(f"=== {name}   variants={variants}")
        for v in variants:
            c = curve(rows, v)
            if all(x != x for x in c):
                continue
            tau, b, ident = fit(c)
            lab = f"tau={tau:.1f}" if ident else "tau not identifiable (flat curve)"
            print(f"   {v:6} f1={c[0]:.1f} f10={c[-1]:.1f} b={b:.1f}  {lab}")


if __name__ == "__main__":
    main()

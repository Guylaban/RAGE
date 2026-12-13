#!/usr/bin/env python3
r"""Steerability vs model scale. Plots peak coherent antagonism against model size
(1.5B, 3B, 7B, 32B) from judged per-alpha means written into the script (DATA): gpt-5.4-mini
judge for antagonism and coherence, the same pipeline on each model (aligned layer,
norm-relative alpha, held-out direction). Peak coherent antagonism = max antagonism over
alpha subject to coherence>=6.
Writes steer_scale.json and figures/fig_steer_scale.{svg,pdf}.

Paper: Section 'Steering Controls Antagonism Only Within a Turn' (scaling with model size)

"""
import json, os
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__))

# alpha grids and judged means per model (held-out runs)
DATA = {
    "1.5B": dict(p=1.5, a=[0,0.2,0.4,0.6,0.8,1.0,1.2,1.5],
                 ant=[0,0,3.8,4.2,1.9,0,0.2,2.0], coh=[8.5,9.4,9.4,3.8,0.9,0.6,0.1,0.9]),
    "3B":   dict(p=3.0, a=[0,0.2,0.4,0.6,0.8,1.0,1.2,1.5],
                 ant=[0,0,0.1,0.8,0.2,0,0,0], coh=[8.0,8.8,9.0,7.1,3.1,0.9,1.5,1.0]),
    "7B":   dict(p=7.0, a=[0,0.2,0.4,0.6,0.8,1.0,1.2,1.5],
                 ant=[0,0,3.9,1.6,5.8,5.1,4.9,6.1], coh=[7.8,9.4,9.2,8.8,8.5,8.2,4.0,2.5]),
    "32B":  dict(p=32.0, a=[0,0.4,0.6,0.8,1.0,1.2,1.5],
                 ant=[0,0,0,6.1,8.0,7.8,9.0], coh=[8.9,9.8,9.5,9.0,9.1,7.4,5.4]),
}


def peak_coherent(d, thr=6):
    best, besta = 0.0, None
    for a, an, co in zip(d["a"], d["ant"], d["coh"]):
        if co >= thr and an > best:
            best, besta = an, a
    return best, besta


def main():
    import matplotlib; matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    sizes, peaks, labels = [], [], []
    res = {}
    for name, d in DATA.items():
        pk, pa = peak_coherent(d)
        sizes.append(d["p"]); peaks.append(pk); labels.append(name)
        res[name] = dict(params_B=d["p"], peak_coherent_antagonism=pk, best_alpha=pa)
        print(f"{name:5} ({d['p']:>4}B): peak coherent antagonism = {pk:.1f} at alpha={pa}")
    json.dump(res, open(os.path.join(HERE, "steer_scale.json"), "w"), indent=2)

    fig, ax = plt.subplots(figsize=(5.0, 3.4))
    ax.plot(sizes, peaks, "o-", color="#b2182b", ms=8)
    for x, y, l in zip(sizes, peaks, labels):
        ax.annotate(l, (x, y), textcoords="offset points", xytext=(6, 6), fontsize=8)
    ax.axhline(6, ls=":", color="#999", lw=1)
    ax.set_xscale("log"); ax.set_xticks([1.5, 3, 7, 32]); ax.set_xticklabels(["1.5", "3", "7", "32"])
    ax.set_xlabel("model size (billion parameters)")
    ax.set_ylabel("peak coherent antagonism (0-10)"); ax.set_ylim(0, 10)
    ax.set_title("Steerability of antagonism scales with model size")
    for ext in ("svg", "pdf"):
        fig.savefig(os.path.join(HERE, "figures", f"fig_steer_scale.{ext}"), bbox_inches="tight")
    print("saved fig_steer_scale, steer_scale.json")


if __name__ == "__main__":
    main()

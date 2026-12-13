#!/usr/bin/env python3
"""Agreement statistics used by the human-validation scripts: Krippendorff's alpha (interval or
nominal), Pearson r, and Cohen's kappa."""
import collections, itertools, math, statistics as st


def krippendorff(units, metric="interval"):
    """units: list of lists of values (one list per item, one entry per rater)."""
    units = [[v for v in u if v is not None] for u in units]
    units = [u for u in units if len(u) >= 2]
    if not units:
        return float("nan")
    if metric == "interval":
        d2 = lambda a, b: (a - b) ** 2
    else:
        d2 = lambda a, b: 0.0 if a == b else 1.0
    o = collections.Counter(); n = 0.0
    for u in units:
        m = len(u)
        for a, b in itertools.permutations(u, 2):
            o[(a, b)] += 1.0 / (m - 1)
        n += m
    vals = sorted({v for u in units for v in u}, key=lambda x: (isinstance(x, str), x))
    nc = collections.Counter()
    for u in units:
        for v in u:
            nc[v] += 1
    Do = sum(o[(c, d)] * d2(c, d) for c in vals for d in vals) / n
    De = sum(nc[c] * nc[d] * d2(c, d) for c in vals for d in vals) / (n * (n - 1))
    return 1 - Do / De if De else float("nan")


def pearson(x, y):
    n = len(x)
    if n < 3: return float("nan")
    mx, my = sum(x)/n, sum(y)/n
    sx = math.sqrt(sum((a-mx)**2 for a in x)); sy = math.sqrt(sum((b-my)**2 for b in y))
    if sx == 0 or sy == 0: return float("nan")
    return sum((a-mx)*(b-my) for a, b in zip(x, y))/(sx*sy)


def cohen_kappa(a, b):
    labs = sorted(set(a) | set(b)); n = len(a)
    po = sum(1 for x, y in zip(a, b) if x == y)/n
    ca, cb = collections.Counter(a), collections.Counter(b)
    pe = sum((ca[l]/n)*(cb[l]/n) for l in labs)
    return (po-pe)/(1-pe) if pe < 1 else float("nan")

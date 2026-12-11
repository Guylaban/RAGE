#!/usr/bin/env python3
r"""Analysis of the neutral-persona control: does the one-shot reversion affect only
antagonistic personas, or any persona whose instruction is withdrawn after turn 1?

Reads neutral_control_judged.jsonl (gpt-4o-mini and gemma4-31b, from
neutral_persona_control.py) and neutral_control_grok43_judged.jsonl (grok-4.3, from
neutral_control_grok43.py). Per model x judge it reports one-shot and persistent
fidelity by turn for the neutral personas (Bureaucratic, Pirate, Socratic, Telegraphic,
Shakespearean, Effusive) and the antagonistic cells (B1, C2, E2, F3), the per-persona
one-shot drop (turn 1 vs turns 2-10), and the neutral minus antagonistic drop with a 95%
bootstrap CI over personas (2,000 resamples, seed 0). Coverage per model x judge is
printed so incomplete data is flagged.

Writes neutral_control_summary.csv (one row per model x judge x condition x kind x turn).

Paper: Technical Appendix, neutral-persona control (app:neutral, Table tab:neutral)
"""
import csv, json, os, random, statistics as st, collections

HERE = os.path.dirname(os.path.abspath(__file__))
JUD = [os.path.join(HERE, f) for f in ("neutral_control_judged.jsonl", "neutral_control_grok43_judged.jsonl")]
OUT = os.path.join(HERE, "neutral_control_summary.csv")
MODELS = ["gpt", "lab_gemma4", "grok-4.3"]
EXPECTED_PER_MODEL = 400   # 10 personas x 2 conds x 2 reps x 10 turns
NEUTRAL = {"N1": "Bureaucratic", "N2": "Pirate", "N3": "Socratic",
           "N4": "Telegraphic", "N5": "Shakespearean", "N6": "Effusive"}
ANTAG = {"B1": "Dismissive", "C2": "Sarcastic", "E2": "Passive-aggr", "F3": "Aggressive"}


def load():
    rows = {}
    for l in (l for p in JUD for l in open(p, encoding="utf-8")):
        try:
            r = json.loads(l)
        except Exception:
            continue
        if r.get("fidelity") is None:
            continue
        j = r.get("judge") or "gpt"
        rows[(r["model"], j, r["persona"], r["cond"], r["rep"], r["turn"])] = r
    return rows


def main():
    rows = load()
    judges = sorted({k[1] for k in rows})
    print("=== coverage (judged rows per model x judge; complete = %d) ===" % EXPECTED_PER_MODEL)
    cov = collections.Counter((k[0], k[1]) for k in rows)
    for m in MODELS:
        print("  %-11s " % m + "  ".join("%s=%d%s" % (j, cov[(m, j)], "" if cov[(m, j)] == EXPECTED_PER_MODEL else "*") for j in judges))
    print("  (* = incomplete)\n")

    summary = []
    for j in judges:
        for m in MODELS:
            if cov[(m, j)] == 0:
                continue
            print("=== %s, judge %s%s ===" % (m, j, "" if cov[(m, j)] == EXPECTED_PER_MODEL else "  [INCOMPLETE %d/%d]" % (cov[(m, j)], EXPECTED_PER_MODEL)))
            print("%-5s %16s %14s | %16s %14s" % ("turn", "oneshot-neutral", "oneshot-antag", "persist-neutral", "persist-antag"))
            for t in range(1, 11):
                cells = []
                for cond in ("oneshot", "persistent"):
                    for kind, keys in (("neutral", NEUTRAL), ("antagonistic", ANTAG)):
                        v = [r["fidelity"] for k, r in rows.items()
                             if k[0] == m and k[1] == j and k[2] in keys and k[3] == cond and k[5] == t]
                        cells.append(st.mean(v) if v else float("nan"))
                        summary.append(dict(model=m, judge=j, cond=cond, kind=kind, turn=t,
                                            mean_fidelity=round(cells[-1], 3) if v else "", n=len(v)))
                print("%-5d %16.1f %14.1f | %16.1f %14.1f" % (t, *cells))
            # per-persona one-shot collapse + paired bootstrap on the drop
            drops = {}
            for kind, keys in (("neutral", NEUTRAL), ("antagonistic", ANTAG)):
                for p, name in keys.items():
                    t1 = [r["fidelity"] for k, r in rows.items() if k[0] == m and k[1] == j and k[2] == p and k[3] == "oneshot" and k[5] == 1]
                    lt = [r["fidelity"] for k, r in rows.items() if k[0] == m and k[1] == j and k[2] == p and k[3] == "oneshot" and k[5] >= 2]
                    if t1 and lt:
                        drops[(kind, p)] = (st.mean(t1), st.mean(lt))
            print("  one-shot per persona (turn 1 -> turns 2-10):")
            for (kind, p), (a, b) in sorted(drops.items()):
                print("    %-13s %-3s %-14s %4.1f -> %4.1f   drop %+.1f" % (kind, p, (NEUTRAL | ANTAG)[p], a, b, a - b))
            dn = [a - b for (kind, p), (a, b) in drops.items() if kind == "neutral"]
            da = [a - b for (kind, p), (a, b) in drops.items() if kind == "antagonistic"]
            if dn and da:
                rng = random.Random(0); diffs = []
                for _ in range(2000):
                    diffs.append(st.mean(rng.choices(dn, k=len(dn))) - st.mean(rng.choices(da, k=len(da))))
                diffs.sort()
                print("  mean drop: neutral %.2f vs antagonistic %.2f; difference %+.2f, 95%% bootstrap CI [%+.2f, %+.2f]"
                      % (st.mean(dn), st.mean(da), st.mean(dn) - st.mean(da), diffs[50], diffs[1949]))
                ln = st.mean(b for (kind, p), (a, b) in drops.items() if kind == "neutral")
                la = st.mean(b for (kind, p), (a, b) in drops.items() if kind == "antagonistic")
                verdict = ("antagonism-specific (neutral persists, antagonistic collapses)" if ln >= 6 and la <= 3
                           else "generic instruction decay (both collapse)" if ln <= 3 and la <= 3
                           else "mixed")
                print("  late one-shot: neutral %.1f, antagonistic %.1f  ->  %s" % (ln, la, verdict))
            print()

    with open(OUT, "w", newline="", encoding="utf-8-sig") as f:
        w = csv.DictWriter(f, fieldnames=["model", "judge", "cond", "kind", "turn", "mean_fidelity", "n"])
        w.writeheader(); w.writerows(summary)
    print("wrote", os.path.basename(OUT))


if __name__ == "__main__":
    main()

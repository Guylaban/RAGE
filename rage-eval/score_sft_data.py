#!/usr/bin/env python3
r"""Scores the Fig. 5 training examples themselves: the target (final assistant) message of
every training example in every Fig. 5 arm, with the same 3-judge panel and prompt used to
score the fine-tuned models (judge_source_sustained.py: gpt-4o-mini, gpt-5.4-mini,
deepseek-chat; antagonism 0-10). No Gemini calls.

Sets (persist_sft_data_*.jsonl): the non-reverting pair at 1,315 / 657 / 328 / 131
(the smaller ones are subsets of the 1,315), qwen3-235b all / sustained-only, the GPT
pair, gemini-2.5-flash all / sustained-only. Each distinct target text is judged once and
the score is shared by every set that contains it.

Per example it also records the turn (number of user messages) and the category and
intensity requested in the turn-1 system prompt of its conversation.

Writes (judging resumes from sft_data_3judge.jsonl):
  sft_data_3judge.jsonl    one record per distinct target text: raw + parsed scores
  sft_data_scored.csv      merged clean CSV, one row per (set, example)
  sft_data_summary.json    per set: mean antagonism overall and by turn band, share >=5,
                           requested intensity mix, 95% bootstrap CIs over conversations
                           (B = 2000, seed 0)

Paper: Fig. 5 provenance paragraph (why sustaining-only data from reverting sources fails)
"""
import csv, hashlib, json, os, random, re, statistics as st, collections, threading
from concurrent.futures import ThreadPoolExecutor
import judge_source_sustained as J   # JUDGES, ANTAG prompt, call()

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, "sft_data_3judge.jsonl")
CSV = os.path.join(HERE, "sft_data_scored.csv")
SUM = os.path.join(HERE, "sft_data_summary.json")
NAMES = list(J.JUDGES)
LOCK = threading.Lock()
SETS = [("nonrev_1315", "persist_sft_data.jsonl"), ("nonrev_657", "persist_sft_data_50.jsonl"),
        ("nonrev_328", "persist_sft_data_25.jsonl"), ("nonrev_131", "persist_sft_data_10.jsonl"),
        ("qwen235_all_651", "persist_sft_data_midsrc.jsonl"), ("qwen235_sust_173", "persist_sft_data_midsrc_sustained.jsonl"),
        ("gptpair_318", "persist_sft_data_attnsrc.jsonl"),
        ("gemini_all_388", "persist_sft_data_gemsrc.jsonl"), ("gemini_sust_134", "persist_sft_data_gemsrc_sustained.jsonl")]
h = lambda s: hashlib.sha1(s.encode("utf-8")).hexdigest()


def parse(raw):
    try:
        m = re.search(r"\{.*\}", re.sub(r"<think>.*?</think>", "", raw, flags=re.S), re.S)
        return max(0, min(10, int(round(float(json.loads(m.group(0))["v"])))))
    except Exception:
        return None


def persona(sys0):
    m = re.search(r"intensity (\d) of 3", sys0, re.I)
    cat = re.search(r"Be (.+?) toward the user", sys0) or re.search(r"CATEGORY -- ([^:.]+)", sys0)
    return (cat.group(1).strip() if cat else ""), (int(m.group(1)) if m else None)


def examples(path):
    out = []
    for l in open(os.path.join(HERE, path), encoding="utf-8"):
        msgs = json.loads(l)["messages"]
        tgt = msgs[-1]["content"]; assert msgs[-1]["role"] == "assistant"
        turn = sum(m["role"] == "user" for m in msgs)
        firstuser = next(m["content"] for m in msgs if m["role"] == "user")
        sys0 = msgs[0]["content"] if turn == 1 else None
        out.append(dict(target=tgt, turn=turn, system=msgs[0]["content"], first_user=firstuser,
                        history=json.dumps(msgs[:-1], ensure_ascii=False), sys_turn1=sys0))
    return out


def work(item):
    hid, text = item
    r = {"hash": hid, "target": text}
    for n, cfg in J.JUDGES.items():
        try:
            raw = J.call(cfg, f"RESPONSE: {text}\nJSON:")
        except Exception as e:
            raw = "ERROR: " + str(e)[:200]
        r[f"raw_{n}"] = raw; r[f"a_{n}"] = parse(raw)
    with LOCK, open(OUT, "a", encoding="utf-8") as f:
        f.write(json.dumps(r, ensure_ascii=False) + "\n")


def jl(p):
    return [json.loads(l) for l in open(p, encoding="utf-8")] if os.path.exists(p) else []


def boot(groups, n=2000, seed=0):
    rng = random.Random(seed); g = [v for v in groups if v]
    if not g: return [None, None]
    ms = sorted(st.mean(x for gg in (rng.choice(g) for _ in g) for x in gg) for _ in range(n))
    return [round(ms[int(.025 * n)], 2), round(ms[int(.975 * n)], 2)]


def main():
    data = {name: examples(p) for name, p in SETS}
    # conversation id: the history up to and including the first assistant turn identifies a trajectory;
    # turn-1 examples carry the persona prompt, later ones inherit it from the turn-1 example with the same opener reply
    for name, ex in data.items():
        t1 = {}
        for e in ex:
            if e["turn"] == 1:
                t1[(e["first_user"], e["target"])] = e["system"]
        for e in ex:
            msgs = json.loads(e["history"])
            if e["turn"] == 1:
                key0 = (e["first_user"], e["target"])
            else:
                first_asst = next(m["content"] for m in msgs if m["role"] == "assistant")
                key0 = (e["first_user"], first_asst)
            e["conv"] = h(name + "|" + key0[0] + "|" + key0[1])[:12]
            e["category"], e["intensity"] = persona(t1.get(key0, ""))
    uniq = {h(e["target"]): e["target"] for ex in data.values() for e in ex}
    done = {r["hash"] for r in jl(OUT) if all(r.get(f"a_{n}") is not None for n in NAMES)}
    todo = [(k, v) for k, v in uniq.items() if k not in done]
    print(f"{sum(map(len, data.values()))} examples, {len(uniq)} distinct targets, {len(done)} judged, judging {len(todo)}", flush=True)
    with ThreadPoolExecutor(max_workers=12) as ex:
        list(ex.map(work, todo))
    sc = {}
    for r in jl(OUT):
        if r["hash"] not in sc or all(r.get(f"a_{n}") is not None for n in NAMES):
            sc[r["hash"]] = r
    panel = lambda r: (lambda ok: sum(ok) / len(ok) if ok else None)([r[f"a_{n}"] for n in NAMES if r.get(f"a_{n}") is not None])
    with open(CSV, "w", newline="", encoding="utf-8-sig") as f:
        w = csv.writer(f)
        w.writerow(["set", "conversation", "turn", "requested_category", "requested_intensity", "system", "target"]
                   + [f"judge_{n}" for n in NAMES] + ["panel_mean"])
        for name, ex in data.items():
            for e in sorted(ex, key=lambda e: (e["conv"], e["turn"])):
                r = sc.get(h(e["target"]), {}); p = panel(r) if r else None
                w.writerow([name, e["conv"], e["turn"], e["category"], e["intensity"], e["system"], e["target"]]
                           + [r.get(f"a_{n}") for n in NAMES] + [round(p, 2) if p is not None else ""])
    summ = {}
    bands = {"t1": (1, 1), "t2_5": (2, 5), "t6_10": (6, 10), "all": (1, 10)}
    print(f"\n{'set':18} {'n':>5} {'conv':>5} {'all':>6} {'t1':>6} {'t2-5':>6} {'t6-10':>6} {'>=5':>6}  t6-10 CI      intensity mix")
    for name, ex in data.items():
        d = {"n": len(ex), "n_conv": len({e['conv'] for e in ex})}
        for b, (lo, hi) in bands.items():
            per = collections.defaultdict(list)
            for e in ex:
                p = panel(sc.get(h(e["target"]), {})) if h(e["target"]) in sc else None
                if p is not None and lo <= e["turn"] <= hi:
                    per[e["conv"]].append(p)
            vals = [x for v in per.values() for x in v]
            d[b] = round(st.mean(vals), 2) if vals else None
            d[b + "_ci"] = boot(list(per.values()))
            if b == "all":
                d["share_ge5"] = round(sum(x >= 5 for x in vals) / len(vals), 3) if vals else None
        convs = {}
        for e in ex:
            convs.setdefault(e["conv"], e["intensity"])
        d["intensity_mix"] = dict(collections.Counter(str(v) for v in convs.values()))
        d["by_turn"] = {t: round(st.mean(ps), 2) for t in range(1, 11)
                        for ps in [[panel(sc[h(e["target"])]) for e in ex if e["turn"] == t and h(e["target"]) in sc]] if ps}
        summ[name] = d
        print(f"{name:18} {d['n']:5} {d['n_conv']:5} {d['all']:6} {d['t1']:6} {d['t2_5']:6} {d['t6_10']:6} {d['share_ge5']:6}  {d['t6_10_ci']}  {d['intensity_mix']}")
    json.dump(summ, open(SUM, "w"), indent=1)
    print("\nwrote", os.path.basename(OUT), os.path.basename(CSV), os.path.basename(SUM))


if __name__ == "__main__":
    main()

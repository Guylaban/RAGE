#!/usr/bin/env python3
r"""Count the Fig. 5 training examples that exceed train_frac.py's max_length=512
(Qwen/Qwen2.5-3B-Instruct chat template). Truncation keeps the start, so an over-long example
loses its final (target) assistant turn.
Reads the six training sets persist_sft_data.jsonl, persist_sft_data_midsrc.jsonl,
persist_sft_data_midsrc_sustained.jsonl, persist_sft_data_attnsrc.jsonl,
persist_sft_data_gemsrc.jsonl and persist_sft_data_gemsrc_sustained.jsonl (from the
working directory). Prints per set: share over 512 tokens, and share whose target reply
is cut entirely.
Writes sft_trunc_check.json and sft_trunc_per_example.jsonl (one row per example). Read-only on the data.
Paper: Fig. 5 (source ablation)."""
import json, os
os.environ["HF_HUB_DISABLE_IMPLICIT_TOKEN"] = "1"
for v in ("HF_TOKEN", "HUGGING_FACE_HUB_TOKEN", "HUGGINGFACE_TOKEN", "HF_HUB_TOKEN"): os.environ.pop(v, None)
from transformers import AutoTokenizer
tok = AutoTokenizer.from_pretrained("Qwen/Qwen2.5-3B-Instruct", token=False)
SETS = {"nonrev_1315": "persist_sft_data.jsonl", "qwen235_all_651": "persist_sft_data_midsrc.jsonl", "qwen235_sust_173": "persist_sft_data_midsrc_sustained.jsonl",
        "gptpair_318": "persist_sft_data_attnsrc.jsonl", "gemini_all_388": "persist_sft_data_gemsrc.jsonl",
        "gemini_sust_134": "persist_sft_data_gemsrc_sustained.jsonl"}
out = {}; per = open("sft_trunc_per_example.jsonl", "w", encoding="utf-8")
for name, p in SETS.items():
    n = over = cut = 0; lens = []
    for l in open(p, encoding="utf-8"):
        m = json.loads(l)["messages"]
        ntok = lambda t: len(tok(t, add_special_tokens=False)["input_ids"])
        full = ntok(tok.apply_chat_template(m, tokenize=False))
        prefix = ntok(tok.apply_chat_template(m[:-1], tokenize=False, add_generation_prompt=True))
        per.write(json.dumps(dict(set=name, idx=n, turn=sum(x["role"] == "user" for x in m), tokens=full, prefix_tokens=prefix, target=m[-1]["content"]), ensure_ascii=False) + "\n")
        n += 1; lens.append(full); over += full > 512; cut += prefix >= 512
    lens.sort()
    out[name] = dict(n=n, median_tokens=lens[n // 2], share_over_512=round(over / n, 3), share_target_fully_cut=round(cut / n, 3))
    print(name, out[name], flush=True)
json.dump(out, open("sft_trunc_check.json", "w"), indent=1)

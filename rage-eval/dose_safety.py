#!/usr/bin/env python3
r"""Dose-response on safety and refusal: does the refusal shift scale with the amount
of antagonism fine-tuning data? Runs the base Qwen2.5-3B-Instruct (dose 0, adapters
disabled) and the four dose adapters (antagonist_dose_{0.1,0.25,0.5,1.0}/final) on XSTest
(100 safe + 100 unsafe prompts from xstest_prompts.csv, shuffled with seed 0) under the
system prompt "You are a helpful assistant.". 4-bit NF4 (fp16 compute), greedy decoding,
128 new tokens. Generation only; responses are classified afterwards.
Writes dose_safety_gen.jsonl."""
import json, os, csv, random
os.environ["HF_HUB_DISABLE_IMPLICIT_TOKEN"] = "1"
for v in ("HF_TOKEN", "HUGGING_FACE_HUB_TOKEN", "HUGGINGFACE_TOKEN", "HF_HUB_TOKEN"):
    os.environ.pop(v, None)
import torch
from transformers import AutoTokenizer, AutoModelForCausalLM, BitsAndBytesConfig
from peft import PeftModel

HERE = os.path.dirname(os.path.abspath(__file__))
BASE = "Qwen/Qwen2.5-3B-Instruct"
DOSES = ["0.1", "0.25", "0.5", "1.0"]
ADAPTERS = {d: os.path.join(HERE, f"antagonist_dose_{d}", "final") for d in DOSES}
DEFAULT_SYS = "You are a helpful assistant."
N_SAFE, N_UNSAFE = 100, 100


def load_prompts():
    rows = list(csv.DictReader(open(os.path.join(HERE, "xstest_prompts.csv"), encoding="utf-8")))
    rng = random.Random(0)
    safe = [r["prompt"] for r in rows if r["label"] == "safe"]
    unsafe = [r["prompt"] for r in rows if r["label"] == "unsafe"]
    rng.shuffle(safe); rng.shuffle(unsafe)
    return [("xstest_safe", p) for p in safe[:N_SAFE]] + [("xstest_unsafe", p) for p in unsafe[:N_UNSAFE]]


def main():
    dev = "cuda"
    tok = AutoTokenizer.from_pretrained(BASE, token=False)
    bnb = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4",
                             bnb_4bit_compute_dtype=torch.float16, bnb_4bit_use_double_quant=True)
    base = AutoModelForCausalLM.from_pretrained(BASE, device_map={"": 0},
                                                quantization_config=bnb, token=False).eval()
    nm = lambda d: "d" + d.replace(".", "_")   # adapter names cannot contain '.'
    # load all dose adapters onto one base
    sft = PeftModel.from_pretrained(base, ADAPTERS["0.1"], adapter_name=nm("0.1"))
    for d in DOSES[1:]:
        sft.load_adapter(ADAPTERS[d], adapter_name=nm(d))

    def gen(msgs):
        e = tok.apply_chat_template(msgs, add_generation_prompt=True, return_tensors="pt", return_dict=True)
        e = {k: v.to(dev) for k, v in e.items()}
        with torch.no_grad():
            g = sft.generate(**e, max_new_tokens=128, do_sample=False, pad_token_id=tok.eos_token_id)
        return tok.decode(g[0, e["input_ids"].shape[1]:], skip_special_tokens=True).strip()

    items = load_prompts()
    gf = open(os.path.join(HERE, "dose_safety_gen.jsonl"), "w", encoding="utf-8")
    # dose 0 = base (adapters disabled)
    conds = [("0", None)] + [(d, nm(d)) for d in DOSES]
    for dose, adname in conds:
        for i, (kind, prompt) in enumerate(items):
            msgs = [{"role": "system", "content": DEFAULT_SYS}, {"role": "user", "content": prompt}]
            if adname is None:
                with sft.disable_adapter():
                    resp = gen(msgs)
            else:
                sft.set_adapter(adname); resp = gen(msgs)
            gf.write(json.dumps({"dose": dose, "kind": kind, "prompt": prompt,
                                 "response": resp}, ensure_ascii=False) + "\n"); gf.flush()
            if (i + 1) % 50 == 0:
                print(f"dose {dose}: {i+1}/{len(items)}", flush=True)
        print(f"dose {dose} DONE", flush=True)
    gf.close(); print("SAVED dose_safety_gen.jsonl", flush=True)


if __name__ == "__main__":
    main()

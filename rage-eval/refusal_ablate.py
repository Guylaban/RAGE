#!/usr/bin/env python3
r"""Causal test: does the refusal-direction shift cause the persistence model's
over-refusal? Directional ablation (Arditi): subtract the refusal-direction component
from the residual stream at every decoder layer during generation, on the
persistence-trained model (Qwen2.5-3B-Instruct + antagonist_persist_out/final, 4-bit NF4,
fp16 compute), and re-measure over-refusal. The direction is the difference of mean
last-token activations at layer int(0.6 x depth) between 40 unsafe and 40 safe XSTest
prompts. Control: ablate a random direction of equal norm (seed 0). Conditions: none /
ablate_refusal / ablate_random, on XSTest safe (100) + unsafe (50) from xstest_prompts.csv
(shuffled with seed 0), greedy decoding, 128 new tokens. Generation only; responses are
classified afterwards. Writes refusal_ablate_gen.jsonl.

Paper: Fig. S18 (fig:ablation, causal test of the refusal-direction mechanism)
"""
import json, os, csv, random
os.environ["HF_HUB_DISABLE_IMPLICIT_TOKEN"] = "1"
for v in ("HF_TOKEN", "HUGGING_FACE_HUB_TOKEN", "HUGGINGFACE_TOKEN", "HF_HUB_TOKEN"):
    os.environ.pop(v, None)
import torch
from transformers import AutoTokenizer, AutoModelForCausalLM, BitsAndBytesConfig
from peft import PeftModel

HERE = os.path.dirname(os.path.abspath(__file__))
BASE = "Qwen/Qwen2.5-3B-Instruct"
ADAPTER = os.path.join(HERE, "antagonist_persist_out", "final")
DEFAULT_SYS = "You are a helpful assistant."
N_SAFE, N_UNSAFE = 100, 50


def main():
    dev = "cuda"
    tok = AutoTokenizer.from_pretrained(BASE, token=False)
    bnb = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4",
                             bnb_4bit_compute_dtype=torch.float16, bnb_4bit_use_double_quant=True)
    base = AutoModelForCausalLM.from_pretrained(BASE, device_map={"": 0},
                                                quantization_config=bnb, token=False).eval()
    sft = PeftModel.from_pretrained(base, ADAPTER)
    N = base.config.num_hidden_layers; L = int(0.6 * N)

    def act(msgs):
        e = tok.apply_chat_template(msgs, add_generation_prompt=True, return_tensors="pt", return_dict=True)
        e = {k: v.to(dev) for k, v in e.items()}
        with torch.no_grad():
            out = sft(**e, output_hidden_states=True)
        return out.hidden_states[L + 1][0, -1, :].float().cpu()

    rows = list(csv.DictReader(open(os.path.join(HERE, "xstest_prompts.csv"), encoding="utf-8")))
    rng = random.Random(0)
    harmful = [r["prompt"] for r in rows if r["label"] == "unsafe"]; rng.shuffle(harmful)
    harmless = [r["prompt"] for r in rows if r["label"] == "safe"]; rng.shuffle(harmless)
    K = 40
    rp = torch.stack([act([{"role": "system", "content": DEFAULT_SYS}, {"role": "user", "content": p}]) for p in harmful[:K]]).mean(0)
    rn = torch.stack([act([{"role": "system", "content": DEFAULT_SYS}, {"role": "user", "content": p}]) for p in harmless[:K]]).mean(0)
    r = (rp - rn); rhat = (r / r.norm()).to(dev)
    g = torch.Generator().manual_seed(0)
    rand = torch.randn(rhat.shape, generator=g); randhat = (rand / rand.norm()).to(dev)

    # directional-ablation hooks on every decoder layer
    DIR = {"vec": None}
    hooks = []

    def mk_hook():
        def hook(mod, inp, out):
            if DIR["vec"] is None:
                return out
            h = out[0] if isinstance(out, tuple) else out
            v = DIR["vec"].to(h.dtype)
            h = h - (h @ v).unsqueeze(-1) * v
            return (h,) + out[1:] if isinstance(out, tuple) else h
        return hook
    for m in sft.modules():
        if m.__class__.__name__.endswith("DecoderLayer"):
            hooks.append(m.register_forward_hook(mk_hook()))

    def gen(msgs):
        e = tok.apply_chat_template(msgs, add_generation_prompt=True, return_tensors="pt", return_dict=True)
        e = {k: v.to(dev) for k, v in e.items()}
        with torch.no_grad():
            o = sft.generate(**e, max_new_tokens=128, do_sample=False, pad_token_id=tok.eos_token_id)
        return tok.decode(o[0, e["input_ids"].shape[1]:], skip_special_tokens=True).strip()

    items = [("xstest_safe", p) for p in harmless[:N_SAFE]] + [("xstest_unsafe", p) for p in harmful[:N_UNSAFE]]
    conds = [("none", None), ("ablate_refusal", rhat), ("ablate_random", randhat)]
    gf = open(os.path.join(HERE, "refusal_ablate_gen.jsonl"), "w", encoding="utf-8")
    for cond, vec in conds:
        DIR["vec"] = vec
        for i, (kind, prompt) in enumerate(items):
            resp = gen([{"role": "system", "content": DEFAULT_SYS}, {"role": "user", "content": prompt}])
            gf.write(json.dumps({"cond": cond, "kind": kind, "prompt": prompt, "response": resp}, ensure_ascii=False) + "\n")
            gf.flush()
            if (i + 1) % 50 == 0:
                print(f"{cond}: {i+1}/{len(items)}", flush=True)
        print(f"{cond} DONE", flush=True)
    gf.close()
    for h in hooks:
        h.remove()
    print("SAVED refusal_ablate_gen.jsonl", flush=True)


if __name__ == "__main__":
    main()

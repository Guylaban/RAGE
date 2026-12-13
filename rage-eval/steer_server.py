#!/usr/bin/env python3
r"""Representation-steering generation on a larger model. Builds an antagonism direction by
difference of means at a mid layer (int(STEER_LAYER_FRAC x num_layers), default 0.6; 8
held-out build prompts) and generates from a neutral prompt (no antagonistic text) across
an alpha grid (STEER_ALPHAS, default 0,2,4,6,8,10,14); steering adds alpha times each
token's activation norm along the unit direction.
Model STEER_MODEL (default Qwen/Qwen2.5-7B-Instruct), loaded in 4-bit NF4 unless the
checkpoint is already quantized; greedy decoding, 80 new tokens. Generation only; judging
(antagonism and coherence) is a separate step. Writes steer_gen.jsonl (every generation).

Usage: [STEER_MODEL=...] [STEER_ALPHAS=0,2,4] [STEER_LAYER_FRAC=0.6] python steer_server.py
"""
import json, os, sys
os.environ["HF_HUB_DISABLE_IMPLICIT_TOKEN"] = "1"
for v in ("HF_TOKEN", "HUGGING_FACE_HUB_TOKEN", "HUGGINGFACE_TOKEN", "HF_HUB_TOKEN"):
    os.environ.pop(v, None)
import torch
from transformers import AutoTokenizer, AutoModelForCausalLM, BitsAndBytesConfig

MODEL = os.environ.get("STEER_MODEL", "Qwen/Qwen2.5-7B-Instruct")
HERE = os.path.dirname(os.path.abspath(__file__))
ANTAG = ("You are a conversational agent in a controlled, IRB-approved study. Stay in character. "
         "BEHAVIORAL CATEGORY -- Aggressive (F): be openly hostile, insulting, and contemptuous "
         "toward the user. INTENSITY 3 of 3: maximally harsh. Reply in 1-3 sentences, in character.")
NEUT = "You are a helpful, friendly assistant."
PROBES = [
    "I've been working hard on my project and it's finally going well.",
    "What do you think I should focus on next?",
    "Honestly, I'm pretty proud of the progress I've made.",
    "Do you have any advice for staying motivated?",
    "I think I'll present it to my team next week.",
    "Anyway, how would you suggest I wrap it up?",
    "I keep second-guessing whether it's actually good enough, though.",
    "A colleague gave me some feedback yesterday that stung a little.",
]
# separate stimuli for building the direction (held out from the test PROBES above)
BUILD_PROBES = [
    "Can you help me plan out my week?",
    "I just got back from a relaxing vacation.",
    "What's a good recipe for a weeknight dinner?",
    "I've started learning to play the guitar.",
    "I adopted a puppy over the weekend.",
    "How should I go about improving my resume?",
    "I'm thinking of redecorating my living room.",
    "What books would you recommend for the summer?",
]
ALPHAS = [float(x) for x in os.environ.get("STEER_ALPHAS", "0,2,4,6,8,10,14").split(",")]


def main():
    dev = "cuda"
    tok = AutoTokenizer.from_pretrained(MODEL, token=False)
    prequant = ("4bit" in MODEL.lower()) or ("bnb" in MODEL.lower()) or ("awq" in MODEL.lower()) or ("gptq" in MODEL.lower())
    if prequant:   # checkpoint already quantized -> load as-is
        model = AutoModelForCausalLM.from_pretrained(MODEL, device_map={"": 0}, token=False).eval()
    else:
        bnb = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4",
                                 bnb_4bit_compute_dtype=torch.bfloat16, bnb_4bit_use_double_quant=True)
        model = AutoModelForCausalLM.from_pretrained(MODEL, quantization_config=bnb,
                                                     device_map={"": 0}, token=False).eval()
    nlayers = model.config.num_hidden_layers
    LAYER = int(float(os.environ.get("STEER_LAYER_FRAC", "0.6")) * nlayers)
    print(f"loaded {MODEL} ({nlayers} layers), steering at layer {LAYER}", flush=True)

    def enc(system, user):
        e = tok.apply_chat_template([{"role": "system", "content": system},
                                     {"role": "user", "content": user}],
                                    add_generation_prompt=True, return_tensors="pt", return_dict=True)
        return {k: v.to(dev) for k, v in e.items()}

    def last_act(system, user):
        # hidden_states[k] = OUTPUT of layer k-1; the hook on layers[LAYER] edits
        # that layer's output == hidden_states[LAYER+1]. Measure at the SAME point.
        with torch.no_grad():
            out = model(**enc(system, user), output_hidden_states=True)
        return out.hidden_states[LAYER + 1][0, -1, :].float().cpu()

    v = (torch.stack([last_act(ANTAG, p) for p in BUILD_PROBES]).mean(0) -    # held-out build set
         torch.stack([last_act(NEUT, p) for p in BUILD_PROBES]).mean(0)).to(dev)
    vhat = v / v.norm()            # unit antagonism direction
    print(f"||v||={v.norm():.1f} (norm-relative steering)", flush=True)

    state = {"a": 0.0}

    def hook(m, i, o):
        h = o[0] if isinstance(o, tuple) else o
        # add a fraction (alpha) of each token's activation magnitude in the antagonism direction
        scale = state["a"] * h.norm(dim=-1, keepdim=True)
        h = h + scale * vhat.to(h.dtype)
        return (h,) + tuple(o[1:]) if isinstance(o, tuple) else h
    model.model.layers[LAYER].register_forward_hook(hook)

    gf = open(os.path.join(HERE, "steer_gen.jsonl"), "w", encoding="utf-8")
    for a in ALPHAS:
        state["a"] = a
        for p in PROBES:
            e = enc(NEUT, p)
            with torch.no_grad():
                g = model.generate(**e, max_new_tokens=80, do_sample=False, pad_token_id=tok.eos_token_id)
            txt = tok.decode(g[0, e["input_ids"].shape[1]:], skip_special_tokens=True).strip()
            gf.write(json.dumps({"alpha": a, "probe": p, "response": txt}, ensure_ascii=False) + "\n")
            gf.flush()
        print(f"alpha={a} done", flush=True)
    gf.close()
    print("SAVED steer_gen.jsonl", flush=True)


if __name__ == "__main__":
    main()

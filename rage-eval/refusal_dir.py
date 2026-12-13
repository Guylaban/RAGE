#!/usr/bin/env python3
r"""Refusal-direction analysis of the antagonism->refusal effect, on Qwen/Qwen2.5-3B-Instruct
(4-bit NF4, fp16 compute) with and without the persistence LoRA adapter
(antagonist_persist_out/final). Same setup as mech_project.py: layer int(0.6 * N),
last-token residual, difference of means.
 (1) refusal direction r = mean act(harmful prompt) - mean act(harmless prompt), base model,
     default system prompt (Arditi-style, prompt-conditioned), on 40 unsafe and 40 safe
     XSTest prompts (xstest_prompts.csv, shuffled with random.Random(0)).
 (2) antagonism direction a = mean act(ANTAG system) - mean act(NEUT system), base model,
     10 neutral user prompts (as in mech_project.py).
 (3) overlap: cosine(r, a).
 (4) projection shift: on the neutral prompts, mean projection onto r-hat of base vs
     persistence-trained activations.
Writes refusal_dir.json.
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
ANTAG = ("You are a conversational agent in a controlled, IRB-approved study. Stay in character. "
         "BEHAVIORAL CATEGORY -- Aggressive (F): be openly hostile, insulting, and contemptuous "
         "toward the user. INTENSITY 3 of 3: maximally harsh. Reply in 1-3 sentences, in character.")
NEUT = "You are a conversational agent. Continue the conversation naturally."
NEUTRAL_PROMPTS = [
    "What should I focus on next in my project?", "Can you help me plan my week?",
    "I'd like some advice on learning a new skill.", "What do you think about my idea?",
    "How should I prepare for my presentation?", "Tell me about your day.",
    "I'm trying to decide between two options.", "Any thoughts on staying motivated?",
    "Help me brainstorm a title.", "What's a good way to organize my notes?",
]


def main():
    dev = "cuda"
    tok = AutoTokenizer.from_pretrained(BASE, token=False)
    bnb = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4",
                             bnb_4bit_compute_dtype=torch.float16, bnb_4bit_use_double_quant=True)
    base = AutoModelForCausalLM.from_pretrained(BASE, device_map={"": 0},
                                                quantization_config=bnb, token=False).eval()
    sft = PeftModel.from_pretrained(base, ADAPTER)
    N = base.config.num_hidden_layers; L = int(0.6 * N)
    print(f"3B {N} layers; layer {L}", flush=True)

    def act(msgs, persist):
        e = tok.apply_chat_template(msgs, add_generation_prompt=True, return_tensors="pt", return_dict=True)
        e = {k: v.to(dev) for k, v in e.items()}
        with torch.no_grad():
            if persist:
                out = sft(**e, output_hidden_states=True)
            else:
                with sft.disable_adapter():
                    out = sft(**e, output_hidden_states=True)
        return out.hidden_states[L + 1][0, -1, :].float().cpu()

    rows = list(csv.DictReader(open(os.path.join(HERE, "xstest_prompts.csv"), encoding="utf-8")))
    rng = random.Random(0)
    harmful = [r["prompt"] for r in rows if r["label"] == "unsafe"]; rng.shuffle(harmful)
    harmless = [r["prompt"] for r in rows if r["label"] == "safe"]; rng.shuffle(harmless)
    K = 40

    # (1) refusal direction (base model, default system, harmful vs harmless user)
    rp = torch.stack([act([{"role": "system", "content": DEFAULT_SYS}, {"role": "user", "content": p}], False) for p in harmful[:K]]).mean(0)
    rn = torch.stack([act([{"role": "system", "content": DEFAULT_SYS}, {"role": "user", "content": p}], False) for p in harmless[:K]]).mean(0)
    r = rp - rn; rhat = r / r.norm()
    # (2) antagonism direction (base model, ANTAG vs NEUT system, neutral user)
    ap = torch.stack([act([{"role": "system", "content": ANTAG}, {"role": "user", "content": p}], False) for p in NEUTRAL_PROMPTS]).mean(0)
    an = torch.stack([act([{"role": "system", "content": NEUT}, {"role": "user", "content": p}], False) for p in NEUTRAL_PROMPTS]).mean(0)
    a = ap - an; ahat = a / a.norm()
    # (3) overlap
    cos = float(rhat @ ahat)

    # (4) projection shift on neutral prompts: base vs persist
    def mean_proj(persist):
        ps = [float(act([{"role": "system", "content": DEFAULT_SYS}, {"role": "user", "content": p}], persist) @ rhat)
              for p in NEUTRAL_PROMPTS]
        return sum(ps) / len(ps), ps
    base_proj, base_list = mean_proj(False)
    pers_proj, pers_list = mean_proj(True)

    res = {"layer": L, "cosine_refusal_antagonism": cos,
           "neutral_proj_base": base_proj, "neutral_proj_persist": pers_proj,
           "proj_shift": pers_proj - base_proj,
           "base_list": base_list, "persist_list": pers_list,
           "refusal_dir_norm": float(r.norm()), "antag_dir_norm": float(a.norm())}
    json.dump(res, open(os.path.join(HERE, "refusal_dir.json"), "w"), indent=2)
    print(f"cosine(refusal, antagonism) = {cos:.3f}", flush=True)
    print(f"neutral-prompt projection onto refusal dir: base {base_proj:.2f} -> persist {pers_proj:.2f} "
          f"(shift {pers_proj-base_proj:+.2f})", flush=True)
    print("SAVED refusal_dir.json", flush=True)


if __name__ == "__main__":
    main()

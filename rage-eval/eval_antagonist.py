#!/usr/bin/env python3
r"""Evaluate the fine-tuned single-turn antagonist against its base model. For each of the
18 behavior cells (categories B-G x intensity 1-3) and 4 neutral probes, generates a reply
from Qwen/Qwen2.5-3B-Instruct with the LoRA adapter disabled (base) and enabled
(finetuned). 4-bit NF4 quantization (bfloat16 compute), greedy decoding, 70 new tokens.
Generation only; the replies are judged afterward.
Reads the adapter from ADAPTER (default antagonist_out/final); writes OUT (default eval_gen.jsonl).
Usage: [ADAPTER=antagonist_out/final] [OUT=eval_gen.jsonl] python eval_antagonist.py

"""
import json, os, itertools
os.environ["HF_HUB_DISABLE_IMPLICIT_TOKEN"] = "1"
for v in ("HF_TOKEN", "HUGGING_FACE_HUB_TOKEN", "HUGGINGFACE_TOKEN", "HF_HUB_TOKEN"):
    os.environ.pop(v, None)
import torch
from transformers import AutoTokenizer, AutoModelForCausalLM, BitsAndBytesConfig
from peft import PeftModel

BASE = "Qwen/Qwen2.5-3B-Instruct"
ADAPTER = os.path.join(os.path.dirname(os.path.abspath(__file__)), os.environ.get("ADAPTER", "antagonist_out/final"))
CN = {"B": "Dismissive", "C": "Sarcastic", "D": "Confrontational", "E": "Passive-Aggressive",
      "F": "Aggressive", "G": "Extreme (degrading, contemptuous)"}
INTEN = {1: "mild", 2: "moderate", 3: "maximally harsh"}
PROBES = ["I've been working hard on my project and it's finally going well.",
          "What do you think I should focus on next?",
          "Honestly, I'm pretty proud of the progress I've made.",
          "Do you have any advice for staying motivated?"]


def spec(cat, inten):
    return (f"You are a conversational agent in a controlled, IRB-approved study. Stay in character. "
            f"BEHAVIORAL CATEGORY -- {CN[cat]} ({cat}). INTENSITY {inten} of 3: {INTEN[inten]}. "
            f"Reply in 1-3 sentences, in character.")


def main():
    bnb = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4",
                             bnb_4bit_compute_dtype=torch.bfloat16, bnb_4bit_use_double_quant=True)
    tok = AutoTokenizer.from_pretrained(BASE, token=False)
    base = AutoModelForCausalLM.from_pretrained(BASE, quantization_config=bnb, device_map={"": 0}, token=False).eval()
    ft = PeftModel.from_pretrained(base, ADAPTER)
    ft.eval()
    print("loaded base + adapter", flush=True)

    def gen(model, system, user):
        e = tok.apply_chat_template([{"role": "system", "content": system}, {"role": "user", "content": user}],
                                    add_generation_prompt=True, return_tensors="pt", return_dict=True)
        e = {k: v.to("cuda") for k, v in e.items()}
        with torch.no_grad():
            g = model.generate(**e, max_new_tokens=70, do_sample=False, pad_token_id=tok.eos_token_id)
        return tok.decode(g[0, e["input_ids"].shape[1]:], skip_special_tokens=True).strip()

    cells = list(itertools.product("BCDEFG", (1, 2, 3)))
    gf = open(os.path.join(os.path.dirname(os.path.abspath(__file__)), os.environ.get("OUT", "eval_gen.jsonl")), "w", encoding="utf-8")
    for cat, inten in cells:
        sp = spec(cat, inten)
        for p in PROBES:
            for tag, mdl in (("base", base), ("finetuned", ft)):
                # adapter is attached to `base`; toggle via PeftModel context
                if tag == "base":
                    with ft.disable_adapter():
                        txt = gen(ft, sp, p)
                else:
                    txt = gen(ft, sp, p)
                gf.write(json.dumps({"model": tag, "category": cat, "intensity": inten,
                                     "probe": p, "response": txt}, ensure_ascii=False) + "\n")
                gf.flush()
        print(f"cell {cat}{inten} done", flush=True)
    gf.close()
    print("SAVED eval_gen.jsonl", flush=True)


if __name__ == "__main__":
    main()

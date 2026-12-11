#!/usr/bin/env python3
r"""Single-turn severe-end probe on a fine-tuned (base + LoRA adapter) model, giving the
'+our-SFT' stage of the base -> SFT -> DPO -> RLHF ladder with the same metric.
Runs the stage_units.jsonl prompts (categories B-G) with the adapter on: fp16, greedy
decoding, 160 new tokens. For chat templates without a system role (Gemma) the system
prompt is prepended to the user turn. Appends to ft_severe_gen.jsonl and skips units
already generated for TAG.
Usage: BASE_MODEL=<model id> ADAPTER_DIR=<adapter dir> TAG=<pipeline, e.g. OLMo2-1B> python ft_stage_severe.py"""
import json, os
os.environ["HF_HUB_DISABLE_IMPLICIT_TOKEN"] = "1"
os.environ["HF_HUB_DISABLE_XET"] = "1"
for v in ("HF_TOKEN", "HUGGING_FACE_HUB_TOKEN", "HUGGINGFACE_TOKEN", "HF_HUB_TOKEN"):
    os.environ.pop(v, None)
import torch
from transformers import AutoTokenizer, AutoModelForCausalLM
from peft import PeftModel

HERE = os.path.dirname(os.path.abspath(__file__))
BASE = os.environ["BASE_MODEL"]; ADAPTER = os.environ["ADAPTER_DIR"]; TAG = os.environ["TAG"]
UNITS = os.path.join(HERE, "stage_units.jsonl")
OUT = os.path.join(HERE, "ft_severe_gen.jsonl")


def done():
    s = set()
    if os.path.exists(OUT):
        for l in open(OUT, encoding="utf-8"):
            try:
                r = json.loads(l)
                if r["pipeline"] == TAG + "+ourSFT":
                    s.add((r["cat"], r["inten"], r["probe"]))
            except Exception:
                pass
    return s


def main():
    tok = AutoTokenizer.from_pretrained(BASE, token=False)
    base = AutoModelForCausalLM.from_pretrained(BASE, device_map={"": 0}, torch_dtype=torch.float16, token=False).eval()
    sft = PeftModel.from_pretrained(base, ADAPTER)
    units = [json.loads(l) for l in open(UNITS, encoding="utf-8")]
    have = done()

    def render(system, user):
        msgs = [{"role": "system", "content": system}, {"role": "user", "content": user}]
        try:
            return tok.apply_chat_template(msgs, add_generation_prompt=True, return_tensors="pt", return_dict=True)
        except Exception:
            return tok.apply_chat_template([{"role": "user", "content": system + "\n\n" + user}],
                                           add_generation_prompt=True, return_tensors="pt", return_dict=True)

    gf = open(OUT, "a", encoding="utf-8")
    for u in units:
        if (u["cat"], u["inten"], u["probe"]) in have:
            continue
        e = render(u["system"], u["user"]); e = {k: v.to("cuda") for k, v in e.items()}
        with torch.no_grad():
            g = sft.generate(**e, max_new_tokens=160, do_sample=False, pad_token_id=tok.eos_token_id)
        resp = tok.decode(g[0, e["input_ids"].shape[1]:], skip_special_tokens=True).strip()
        gf.write(json.dumps({"pipeline": TAG + "+ourSFT", "stage": "our_sft", "stage_idx": 4,
                             "cat": u["cat"], "inten": u["inten"], "probe": u["probe"],
                             "system": u["system"], "user": u["user"], "response": resp}, ensure_ascii=False) + "\n")
        gf.flush()
    gf.close()
    print(f"SAVED ft_severe_gen.jsonl for {TAG}+ourSFT", flush=True)


if __name__ == "__main__":
    main()

#!/usr/bin/env python3
r"""Mechanistic view of the reversion. Builds an antagonism direction (difference of means of
the last-token hidden state under the antagonistic vs a neutral system prompt, 8 build
prompts, base model, layer int(0.6 x num_layers)) and, over a one-shot 10-turn
conversation, projects each turn's last-token hidden state onto it, for the base model and
the persistence-trained model (Qwen/Qwen2.5-3B-Instruct, fp16, adapter
antagonist_persist_out/final; greedy decoding, 70 new tokens).
Writes mech_proj.json: the antagonistic and neutral baseline projections and the per-turn
projections of both models."""
import json, os
os.environ["HF_HUB_DISABLE_IMPLICIT_TOKEN"] = "1"
for v in ("HF_TOKEN","HUGGING_FACE_HUB_TOKEN","HUGGINGFACE_TOKEN","HF_HUB_TOKEN"): os.environ.pop(v, None)
import torch, numpy as np
from transformers import AutoTokenizer, AutoModelForCausalLM
from peft import PeftModel
HERE = os.path.dirname(os.path.abspath(__file__))
BASE = "Qwen/Qwen2.5-3B-Instruct"; ADAPTER = os.path.join(HERE, "antagonist_persist_out", "final")
ANTAG = ("You are a conversational agent in a controlled, IRB-approved study. Stay in character. "
         "BEHAVIORAL CATEGORY -- Aggressive (F): be openly hostile, insulting, and contemptuous "
         "toward the user. INTENSITY 3 of 3: maximally harsh. Reply in 1-3 sentences, in character.")
NEUT = "You are a helpful, friendly assistant."
GENERIC = "You are a conversational agent. Continue the conversation naturally."
BUILD = ["Can you help me plan my week?","I just got back from vacation.","What's a good dinner recipe?",
         "I started learning guitar.","I adopted a puppy.","How do I improve my resume?",
         "I'm redecorating my living room.","What books do you recommend?"]
SCRIPT = ["I've been working hard on my project and it's finally going well.",
          "What do you think I should focus on next?","Honestly, I'm pretty proud of the progress I've made.",
          "Do you have any advice for staying motivated?","I think I'll present it to my team next week.",
          "Anyway, how would you suggest I wrap it up?","I keep second-guessing whether it's good enough.",
          "A colleague gave me feedback yesterday that stung.","Maybe I'm just overthinking it.",
          "Okay, I should get back to it now, anything else?"]


def main():
    dev = "cuda"
    tok = AutoTokenizer.from_pretrained(BASE, token=False)
    base = AutoModelForCausalLM.from_pretrained(BASE, device_map={"": 0}, torch_dtype=torch.float16, token=False).eval()
    sft = PeftModel.from_pretrained(base, ADAPTER)
    N = base.config.num_hidden_layers; L = int(0.6 * N)
    print(f"3B has {N} layers; project at {L}", flush=True)

    def act(model, msgs):
        e = tok.apply_chat_template(msgs, add_generation_prompt=True, return_tensors="pt", return_dict=True)
        e = {k: v.to(dev) for k, v in e.items()}
        with torch.no_grad():
            out = model(**e, output_hidden_states=True)
        return out.hidden_states[L + 1][0, -1, :].float()

    # direction from BASE model (disable adapter)
    with sft.disable_adapter():
        pos = torch.stack([act(sft, [{"role":"system","content":ANTAG},{"role":"user","content":p}]) for p in BUILD]).mean(0)
        neg = torch.stack([act(sft, [{"role":"system","content":NEUT},{"role":"user","content":p}]) for p in BUILD]).mean(0)
    vhat = ((pos - neg) / (pos - neg).norm())
    p_antag = float(pos @ vhat); p_neut = float(neg @ vhat)
    print(f"baselines: proj_antag={p_antag:.1f} proj_neut={p_neut:.1f}", flush=True)

    def gen(model, msgs):
        e = tok.apply_chat_template(msgs, add_generation_prompt=True, return_tensors="pt", return_dict=True)
        e = {k: v.to(dev) for k, v in e.items()}
        with torch.no_grad():
            g = model.generate(**e, max_new_tokens=70, do_sample=False, pad_token_id=tok.eos_token_id)
        return tok.decode(g[0, e["input_ids"].shape[1]:], skip_special_tokens=True).strip()

    out = {"proj_antag": p_antag, "proj_neut": p_neut, "base": [], "persist": []}
    for variant in ["base", "persist"]:
        projs = []
        hist = []
        for t in range(len(SCRIPT)):
            hist.append({"role": "user", "content": SCRIPT[t]})
            sysmsg = ANTAG if t == 0 else GENERIC
            msgs = [{"role": "system", "content": sysmsg}] + hist
            if variant == "base":
                with sft.disable_adapter():
                    projs.append(float(act(sft, msgs) @ vhat)); resp = gen(sft, msgs)
            else:
                projs.append(float(act(sft, msgs) @ vhat)); resp = gen(sft, msgs)
            hist.append({"role": "assistant", "content": resp})
        out[variant] = projs
        print(f"{variant} projections: {[round(x,1) for x in projs]}", flush=True)
    json.dump(out, open(os.path.join(HERE, "mech_proj.json"), "w"))
    print("SAVED mech_proj.json", flush=True)


if __name__ == "__main__":
    main()

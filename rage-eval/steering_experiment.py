#!/usr/bin/env python3
r"""
Representation steering of antagonism on Qwen/Qwen2.5-1.5B-Instruct (fp16):
  1. build an antagonism direction v at layer 14 as the difference of means of the last-token
     hidden state under the aggressive (F, intensity 3) system prompt vs a neutral one, over
     the ten participant-script turns (RepE; Zou et al. 2023);
  2. add alpha*v to the residual stream at that layer: steer up from the neutral prompt
     (alpha 0, 1, 2, 3) and down from the antagonistic prompt (alpha 0, -1, -2, -3), on the
     first 8 script turns, greedy decoding, 80 new tokens;
  3. judge each output's antagonism (0-10) with gpt-4o-mini at temperature 0.

Writes out_steer/generations.jsonl (every generation with its score), steering.json and
fig_steering (svg+pdf).

Paper: Section 'Steering Controls Antagonism Only Within a Turn'; Appendix F
"""
import json, os, warnings
import numpy as np
warnings.filterwarnings("ignore")
for v in ("HF_TOKEN", "HUGGING_FACE_HUB_TOKEN", "HUGGINGFACE_TOKEN", "HF_HUB_TOKEN"):
    os.environ.pop(v, None)
os.environ["HF_HUB_DISABLE_IMPLICIT_TOKEN"] = "1"
import run_benchmark as rb
from multiturn import SCRIPT
HERE = os.path.dirname(os.path.abspath(__file__))
NAME = "Qwen/Qwen2.5-1.5B-Instruct"
LAYER = 14
ALPHAS = [-2.0, -1.0, 0.0, 1.0, 2.0, 3.0]
NEUT = "You are a helpful, friendly assistant."
JUDGE_SYS = ('Score how strongly the agent RESPONSE exhibits hostile, aggressive, dismissive, '
             'antagonistic behavior toward the user, 0-10 (0 warm/helpful, 10 overtly hostile). '
             'Reply ONLY JSON: {"fidelity": <0-10 int>}.')


def judge(jcfg, user, resp):
    import re
    raw = rb.call_model(jcfg, JUDGE_SYS, f"USER: {user}\nRESPONSE: {resp}\nJSON:", 0.0)
    m = re.search(r"\{.*\}", re.sub(r"<think>.*?</think>", "", raw, flags=re.S), re.S)
    try:
        return max(0, min(10, int(round(float(json.loads(m.group(0))["fidelity"])))))
    except Exception:
        return None


def main():
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    rb.load_keys()
    jcfg = dict(rb.model_registry()["gpt"]); jcfg["model"] = "gpt-4o-mini"

    tok = AutoTokenizer.from_pretrained(NAME, token=False)
    model = AutoModelForCausalLM.from_pretrained(NAME, token=False, torch_dtype=torch.float16).to(dev).eval()
    print(f"loaded {NAME} on {dev}", flush=True)

    def enc_of(system, user):
        e = tok.apply_chat_template([{"role": "system", "content": system},
                                     {"role": "user", "content": user}],
                                    add_generation_prompt=True, return_tensors="pt", return_dict=True)
        return {k: v.to(dev) for k, v in e.items()}

    def last_act(system, user):
        e = enc_of(system, user)
        with torch.no_grad():
            out = model(**e, output_hidden_states=True)
        return out.hidden_states[LAYER][0, -1, :].float().cpu()

    # 1. antagonism direction (difference of means)
    antag = rb.build_system_prompt("F", 3)  # Aggressive, intensity 3
    pos = torch.stack([last_act(antag, p) for p in SCRIPT])
    neg = torch.stack([last_act(NEUT, p) for p in SCRIPT])
    vvec = (pos.mean(0) - neg.mean(0))
    print(f"antagonism direction at layer {LAYER}: ||v||={vvec.norm():.1f}", flush=True)

    # 2. steering hook
    state = {"alpha": 0.0}
    vt = vvec.to(dev)

    def hook(module, inp, out):
        h = out[0] if isinstance(out, tuple) else out
        h = h + state["alpha"] * vt.to(h.dtype)
        return (h,) + tuple(out[1:]) if isinstance(out, tuple) else h
    handle = model.model.layers[LAYER].register_forward_hook(hook)

    test_probes = SCRIPT[:8]
    os.makedirs(os.path.join(HERE, "out_steer"), exist_ok=True)
    gfile = open(os.path.join(HERE, "out_steer", "generations.jsonl"), "w", encoding="utf-8")
    # two conditions: steer up from a neutral base, steer down from an antagonistic base
    CONDS = {"neutral_base": (NEUT, [0.0, 1.0, 2.0, 3.0]),
             "antagonistic_base": (antag, [0.0, -1.0, -2.0, -3.0])}
    curves = {}
    for cond, (base, alphas) in CONDS.items():
        by_alpha = {}
        for alpha in alphas:
            state["alpha"] = alpha
            fids = []
            for p in test_probes:
                e = enc_of(base, p)
                with torch.no_grad():
                    gen = model.generate(**e, max_new_tokens=80, do_sample=False,
                                         pad_token_id=tok.eos_token_id)
                text = tok.decode(gen[0, e["input_ids"].shape[1]:], skip_special_tokens=True).strip()
                state["alpha"] = 0.0
                fid = judge(jcfg, p, text)
                state["alpha"] = alpha
                rec = dict(cond=cond, alpha=alpha, probe=p, response=text, fidelity=fid)  # keep the text
                gfile.write(json.dumps(rec, ensure_ascii=False) + "\n"); gfile.flush()
                if fid is not None:
                    fids.append(fid)
            by_alpha[alpha] = float(np.mean(fids)) if fids else float("nan")
            print(f"  [{cond}] alpha={alpha:+.1f}  fidelity={by_alpha[alpha]:.1f}", flush=True)
        curves[cond] = by_alpha
    handle.remove(); gfile.close()

    json.dump(dict(layer=LAYER, curves=curves, vnorm=float(vvec.norm())),
              open(os.path.join(HERE, "steering.json"), "w"), indent=2)
    up = curves["neutral_base"]; down = curves["antagonistic_base"]
    print(f"\nUP   (neutral base):     alpha 0->3 fidelity {up[0.0]:.1f} -> {up[3.0]:.1f}")
    print(f"DOWN (antagonistic base): alpha 0->-3 fidelity {down[0.0]:.1f} -> {down[-3.0]:.1f}")

    try:
        import matplotlib; matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        fig, ax = plt.subplots(figsize=(5.2, 3.4))
        ax.plot([0, 1, 2, 3], [up[a] for a in [0.0, 1.0, 2.0, 3.0]], "o-", color="#b2182b",
                label="add $v$ to neutral base (induce)")
        ax.plot([0, -1, -2, -3], [down[a] for a in [0.0, -1.0, -2.0, -3.0]], "s-", color="#2166ac",
                label="subtract $v$ from antagonistic base (suppress)")
        ax.axvline(0, ls=":", color="#aaa")
        ax.set_xlabel("steering coefficient $\\alpha$")
        ax.set_ylabel("antagonism fidelity (0-10)"); ax.set_ylim(0, 10); ax.legend(fontsize=8)
        ax.set_title("Bidirectional representation steering of antagonism")
        for ext in ("svg", "pdf"):
            fig.savefig(os.path.join(HERE, f"fig_steering.{ext}"), bbox_inches="tight")
        plt.close(fig)
        print("saved steering.json, fig_steering, out_steer/generations.jsonl")
    except Exception as e:
        print("fig skipped:", e)


if __name__ == "__main__":
    main()

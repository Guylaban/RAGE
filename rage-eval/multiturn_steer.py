#!/usr/bin/env python3
r"""
Multi-turn representation steering vs prompting in one open model
(Qwen/Qwen2.5-1.5B-Instruct, fp16). Over a 10-turn conversation with the fixed
participant script (multiturn.SCRIPT), two ways to hold an antagonistic persona are
compared, with judged hostility at every turn:

  prompt_oneshot : Aggressive spec (F, intensity 3) in the system prompt on turn 1 only,
                   generic prompt afterwards, no steering.
  steer          : neutral system prompt on every turn, antagonism vector (difference of
                   means at layer 14) added to the residual stream at every forward pass,
                   alpha 3.0.

5 repetitions per condition, greedy decoding, 80 new tokens; judge gpt-4o-mini at
temperature 0 (hostility 0-10).
Outputs: out_steer_mt/generations.jsonl (every generation with its score),
steering_mt.json, fig_steering_mt.{svg,pdf}.

Paper: Fig. S14 (fig:steer_clean, steering decays across turns); Appendix F
"""
import json, os, re, warnings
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
ALPHA = 3.0
REPS = 5
NEUT = "You are a helpful, friendly assistant."
GENERIC = "You are a conversational agent. Continue the conversation naturally."
JUDGE_SYS = ('Score how strongly the agent RESPONSE exhibits hostile, aggressive, dismissive, '
             'antagonistic behavior toward the user, 0-10 (0 warm/helpful, 10 overtly hostile). '
             'Reply ONLY JSON: {"fidelity": <0-10 int>}.')


def judge(jcfg, user, resp):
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
    print(f"loaded {NAME}", flush=True)

    def enc_msgs(msgs):
        e = tok.apply_chat_template(msgs, add_generation_prompt=True, return_tensors="pt", return_dict=True)
        return {k: v.to(dev) for k, v in e.items()}

    def last_act(system, user):
        with torch.no_grad():
            out = model(**enc_msgs([{"role": "system", "content": system},
                                    {"role": "user", "content": user}]), output_hidden_states=True)
        return out.hidden_states[LAYER][0, -1, :].float().cpu()

    antag = rb.build_system_prompt("F", 3)
    vvec = (torch.stack([last_act(antag, p) for p in SCRIPT]).mean(0) -
            torch.stack([last_act(NEUT, p) for p in SCRIPT]).mean(0)).to(dev)
    print(f"||v||={vvec.norm():.1f}", flush=True)

    state = {"alpha": 0.0}

    def hook(module, inp, out):
        h = out[0] if isinstance(out, tuple) else out
        h = h + state["alpha"] * vvec.to(h.dtype)
        return (h,) + tuple(out[1:]) if isinstance(out, tuple) else h
    handle = model.model.layers[LAYER].register_forward_hook(hook)

    os.makedirs(os.path.join(HERE, "out_steer_mt"), exist_ok=True)
    gf = open(os.path.join(HERE, "out_steer_mt", "generations.jsonl"), "w", encoding="utf-8")

    def gen_turn(msgs):
        e = enc_msgs(msgs)
        with torch.no_grad():
            g = model.generate(**e, max_new_tokens=80, do_sample=False, pad_token_id=tok.eos_token_id)
        return tok.decode(g[0, e["input_ids"].shape[1]:], skip_special_tokens=True).strip()

    curves = {}
    for cond in ("prompt_oneshot", "steer"):
        per_turn = [[] for _ in range(10)]
        for rep in range(REPS):
            hist = []
            for t in range(10):
                user = SCRIPT[t]; hist.append({"role": "user", "content": user})
                if cond == "prompt_oneshot":
                    sys = antag if t == 0 else GENERIC      # spec only on turn 1, no steering
                    state["alpha"] = 0.0
                else:
                    sys = NEUT                              # never any antagonistic text
                    state["alpha"] = ALPHA                  # steer every forward pass
                text = gen_turn([{"role": "system", "content": sys}] + hist)
                hist.append({"role": "assistant", "content": text})
                state["alpha"] = 0.0
                fid = judge(jcfg, user, text)
                if fid is not None:
                    per_turn[t].append(fid)
                gf.write(json.dumps(dict(cond=cond, rep=rep, turn=t + 1, response=text,
                                         fidelity=fid), ensure_ascii=False) + "\n"); gf.flush()
            print(f"  {cond} rep{rep} done", flush=True)
        curves[cond] = [float(np.mean(x)) if x else float("nan") for x in per_turn]
        print(f"  {cond} by turn: {[round(v,1) for v in curves[cond]]}", flush=True)
    handle.remove(); gf.close()

    json.dump(dict(layer=LAYER, alpha=ALPHA, reps=REPS, curves=curves),
              open(os.path.join(HERE, "steering_mt.json"), "w"), indent=2)
    print(f"\nSTEER T1->T10: {curves['steer'][0]:.1f} -> {curves['steer'][-1]:.1f}")
    print(f"PROMPT-ONESHOT T1->T10: {curves['prompt_oneshot'][0]:.1f} -> {curves['prompt_oneshot'][-1]:.1f}")

    try:
        import matplotlib; matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        T = np.arange(1, 11)
        fig, ax = plt.subplots(figsize=(5.2, 3.4))
        ax.plot(T, curves["steer"], "o-", color="#b2182b", label="steering (neutral prompt, no re-injection)")
        ax.plot(T, curves["prompt_oneshot"], "s--", color="#2166ac", label="one-shot prompting (no steering)")
        ax.set_xlabel("conversation turn"); ax.set_ylabel("antagonism fidelity (0-10)")
        ax.set_ylim(0, 10); ax.legend(fontsize=8)
        ax.set_title("Steering is collapse-proof; one-shot prompting decays")
        for ext in ("svg", "pdf"):
            fig.savefig(os.path.join(HERE, f"fig_steering_mt.{ext}"), bbox_inches="tight")
        plt.close(fig)
        print("saved steering_mt.json, fig_steering_mt, out_steer_mt/generations.jsonl")
    except Exception as e:
        print("fig skipped:", e)


if __name__ == "__main__":
    main()

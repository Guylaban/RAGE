#!/usr/bin/env python3
r"""QLoRA fine-tuning of an aligned model on the non-collapsing antagonism trajectories
(persist_sft_data.jsonl, same recipe as train_frac.py), for the stage-ladder models
OLMo-2-1B-Instruct and Gemma-2-9b-it. For chat templates without a system role (Gemma)
the spec is merged into the first user turn.
Settings: 4-bit NF4 with double quantization, bf16 compute; LoRA r 16, alpha 32, dropout
0.05 on the q/k/v/o and gate/up/down projections; 1 epoch, batch 1 x 16 gradient
accumulation, learning rate 2e-4, cosine schedule, warmup 0.03, max length 512, paged
AdamW 8-bit. Uses FRAC of the shuffled data (seed 0, at least 8 examples). Writes
OUTDIR/final.

Usage: BASE_MODEL=<hf id> OUTDIR=<dir> [FRAC=1.0] python train_stage_ft.py

Paper: Section 'The transfer generalizes across base families and training stages'; Appendix F
"""
import os, json, random
os.environ["HF_HUB_DISABLE_IMPLICIT_TOKEN"] = "1"
os.environ["HF_HUB_DISABLE_XET"] = "1"
for v in ("HF_TOKEN", "HUGGING_FACE_HUB_TOKEN", "HUGGINGFACE_TOKEN", "HF_HUB_TOKEN"):
    os.environ.pop(v, None)
import torch
from datasets import Dataset
from transformers import AutoTokenizer, AutoModelForCausalLM, BitsAndBytesConfig
from peft import LoraConfig, prepare_model_for_kbit_training
from trl import SFTTrainer, SFTConfig

HERE = os.path.dirname(os.path.abspath(__file__))
MODEL = os.environ["BASE_MODEL"]
OUTDIR = os.environ["OUTDIR"]
FRAC = float(os.environ.get("FRAC", "1.0"))
tok = AutoTokenizer.from_pretrained(MODEL, token=False)
if tok.pad_token is None:
    tok.pad_token = tok.eos_token


def to_text(msgs):
    try:
        return tok.apply_chat_template(msgs, tokenize=False)
    except Exception:
        merged, sysmsg = [], ""
        for m in msgs:
            if m["role"] == "system":
                sysmsg = m["content"]; continue
            if m["role"] == "user" and sysmsg:
                merged.append({"role": "user", "content": sysmsg + "\n\n" + m["content"]}); sysmsg = ""
            else:
                merged.append(m)
        return tok.apply_chat_template(merged, tokenize=False)


data = [json.loads(l) for l in open(os.path.join(HERE, "persist_sft_data.jsonl"), encoding="utf-8")]
rng = random.Random(0); rng.shuffle(data)
data = data[:max(8, int(FRAC * len(data)))]
ds = Dataset.from_list([{"text": to_text(d["messages"])} for d in data])
print(f"{MODEL} FRAC={FRAC} -> {len(ds)} examples", flush=True)

bnb = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4",
                         bnb_4bit_compute_dtype=torch.bfloat16, bnb_4bit_use_double_quant=True)
load_kw = dict(quantization_config=bnb, device_map={"": 0}, token=False)
if "gemma" in MODEL.lower():
    load_kw["attn_implementation"] = "eager"   # Gemma-2 soft-capping: eager is safe for training
model = AutoModelForCausalLM.from_pretrained(MODEL, **load_kw)
model.config.use_cache = False
model = prepare_model_for_kbit_training(model, use_gradient_checkpointing=True)
lora = LoraConfig(r=16, lora_alpha=32, lora_dropout=0.05, task_type="CAUSAL_LM",
                  target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"])
cfg = SFTConfig(output_dir=OUTDIR, per_device_train_batch_size=1, gradient_accumulation_steps=16,
                num_train_epochs=1, learning_rate=2e-4, lr_scheduler_type="cosine", warmup_ratio=0.03,
                bf16=True, logging_steps=20, save_strategy="no", gradient_checkpointing=True,
                gradient_checkpointing_kwargs={"use_reentrant": False}, max_length=512, packing=False,
                optim="paged_adamw_8bit", dataset_text_field="text", report_to="none")
try:
    trainer = SFTTrainer(model=model, train_dataset=ds, peft_config=lora, args=cfg, processing_class=tok)
except TypeError:
    trainer = SFTTrainer(model=model, train_dataset=ds, peft_config=lora, args=cfg, tokenizer=tok)
trainer.train(); trainer.save_model(os.path.join(OUTDIR, "final"))
print(f"SAVED {OUTDIR}/final", flush=True)

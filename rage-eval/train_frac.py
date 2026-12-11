#!/usr/bin/env python3
"""Train a persistence adapter on a fraction of the non-collapsing data (dose-response).

Shuffles the training set with random.Random(0) and keeps the first max(8, FRAC * n)
examples. QLoRA on Qwen/Qwen2.5-3B-Instruct: 4-bit NF4 (bfloat16 compute), LoRA r=16,
alpha 32, dropout 0.05 on q/k/v/o/gate/up/down projections; batch 1 x 16 gradient
accumulation, learning rate 2e-4, cosine schedule, warmup 0.03, paged AdamW 8-bit,
1 epoch, max_length 512, seed 42 (EPOCHS, MAXLEN, SEED override these).
Reads DATA (default persist_sft_data.jsonl); writes the adapter to OUTDIR/final.
Usage: FRAC=<0..1> OUTDIR=<dir> [DATA=...] [BASE_MODEL=...] [MAXLEN=512] [EPOCHS=1] [SEED=42] python train_frac.py

Paper: Fig. 5 (source ablation) and Fig. S24 (fig:dose, dose-response); Appendix F (QLoRA recipe)

"""
import os, sys, json, random
os.environ["HF_HUB_DISABLE_IMPLICIT_TOKEN"] = "1"
for v in ("HF_TOKEN","HUGGING_FACE_HUB_TOKEN","HUGGINGFACE_TOKEN","HF_HUB_TOKEN"): os.environ.pop(v, None)
import torch
from datasets import Dataset
from transformers import AutoTokenizer, AutoModelForCausalLM, BitsAndBytesConfig
from peft import LoraConfig, prepare_model_for_kbit_training
from trl import SFTTrainer, SFTConfig
HERE = os.path.dirname(os.path.abspath(__file__))
MODEL = os.environ.get("BASE_MODEL", "Qwen/Qwen2.5-3B-Instruct")
FRAC = float(os.environ["FRAC"]); OUTDIR = os.environ["OUTDIR"]
tok = AutoTokenizer.from_pretrained(MODEL, token=False)
if tok.pad_token is None: tok.pad_token = tok.eos_token
DATA = os.environ.get("DATA", "persist_sft_data.jsonl")  # source-ablation arms override this
data = [json.loads(l) for l in open(os.path.join(HERE, DATA), encoding="utf-8")]
rng = random.Random(0); rng.shuffle(data)
data = data[:max(8, int(FRAC * len(data)))]
ds = Dataset.from_list([{"text": tok.apply_chat_template(d["messages"], tokenize=False)} for d in data])
print(f"FRAC={FRAC} -> {len(ds)} examples, max_length={os.environ.get('MAXLEN', '512')}", flush=True)
bnb = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4", bnb_4bit_compute_dtype=torch.bfloat16, bnb_4bit_use_double_quant=True)
model = AutoModelForCausalLM.from_pretrained(MODEL, quantization_config=bnb, device_map={"": 0}, token=False)
model.config.use_cache = False
model = prepare_model_for_kbit_training(model, use_gradient_checkpointing=True)
lora = LoraConfig(r=16, lora_alpha=32, lora_dropout=0.05, task_type="CAUSAL_LM",
                  target_modules=["q_proj","k_proj","v_proj","o_proj","gate_proj","up_proj","down_proj"])
cfg = SFTConfig(output_dir=OUTDIR, per_device_train_batch_size=1, gradient_accumulation_steps=16,
                num_train_epochs=int(os.environ.get("EPOCHS", "1")), learning_rate=2e-4, lr_scheduler_type="cosine", warmup_ratio=0.03,
                bf16=True, logging_steps=20, save_strategy="no", gradient_checkpointing=True,
                gradient_checkpointing_kwargs={"use_reentrant": False}, max_length=int(os.environ.get("MAXLEN", "512")), packing=False,  # 512 by default; the Fig. 5 arms use MAXLEN=3072
                optim="paged_adamw_8bit", dataset_text_field="text", report_to="none",
                seed=int(os.environ.get("SEED", "42")))  # 42 = the trainer default
try: trainer = SFTTrainer(model=model, train_dataset=ds, peft_config=lora, args=cfg, processing_class=tok)
except TypeError: trainer = SFTTrainer(model=model, train_dataset=ds, peft_config=lora, args=cfg, tokenizer=tok)
trainer.train(); trainer.save_model(os.path.join(OUTDIR, "final"))
print(f"SAVED {OUTDIR}/final", flush=True)

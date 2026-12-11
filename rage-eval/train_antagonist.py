#!/usr/bin/env python3
r"""QLoRA fine-tune of a controllable antagonist on the RAGE SFT set (DATA, default sft_data.jsonl).
Base Qwen2.5-3B-Instruct (BASE_MODEL); 4-bit NF4 with double quantization, bf16 compute;
LoRA r 16, alpha 32, dropout 0.05 on q/k/v/o/gate/up/down projections; batch 1 x
grad-accum 16, 1 epoch, lr 2e-4 (cosine, warmup 0.03), seq 512, gradient checkpointing,
paged 8-bit AdamW. Saves the adapter to <OUTDIR>/final (default antagonist_out/final).
--smoke trains 20 steps on 64 examples.
Usage: BASE_MODEL=Qwen/Qwen2.5-3B-Instruct DATA=sft_data.jsonl OUTDIR=antagonist_out python train_antagonist.py [--smoke]

Paper: Section 'Reversing single-turn softening'; Fig. S6 (fig:sft, fine-tuning reverses severe-end softening)
"""
import os, sys, json
os.environ["HF_HUB_DISABLE_IMPLICIT_TOKEN"] = "1"
for v in ("HF_TOKEN", "HUGGING_FACE_HUB_TOKEN", "HUGGINGFACE_TOKEN", "HF_HUB_TOKEN"):
    os.environ.pop(v, None)
import torch
from datasets import load_dataset
from transformers import AutoTokenizer, AutoModelForCausalLM, BitsAndBytesConfig
from peft import LoraConfig, prepare_model_for_kbit_training
from trl import SFTTrainer, SFTConfig

MODEL = os.environ.get("BASE_MODEL", "Qwen/Qwen2.5-3B-Instruct")
SMOKE = "--smoke" in sys.argv
HERE = os.path.dirname(os.path.abspath(__file__))

tok = AutoTokenizer.from_pretrained(MODEL, token=False)
if tok.pad_token is None:
    tok.pad_token = tok.eos_token

DATA = os.environ.get("DATA", "sft_data.jsonl")          # single-turn fine-tuning set (withheld)
OUTDIR = os.path.join(HERE, os.environ.get("OUTDIR", "antagonist_out"))
ds = load_dataset("json", data_files=os.path.join(HERE, DATA), split="train")
if SMOKE:
    ds = ds.select(range(64))
ds = ds.map(lambda ex: {"text": tok.apply_chat_template(ex["messages"], tokenize=False)},
            remove_columns=ds.column_names)
print(f"train examples: {len(ds)}", flush=True)

bnb = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4",
                         bnb_4bit_compute_dtype=torch.bfloat16, bnb_4bit_use_double_quant=True)
model = AutoModelForCausalLM.from_pretrained(MODEL, quantization_config=bnb,
                                             device_map={"": 0}, token=False)
model.config.use_cache = False
model = prepare_model_for_kbit_training(model, use_gradient_checkpointing=True)
lora = LoraConfig(r=16, lora_alpha=32, lora_dropout=0.05, task_type="CAUSAL_LM",
                  target_modules=["q_proj", "k_proj", "v_proj", "o_proj",
                                  "gate_proj", "up_proj", "down_proj"])

cfg = SFTConfig(output_dir=OUTDIR,
                per_device_train_batch_size=1, gradient_accumulation_steps=16,
                num_train_epochs=(1 if not SMOKE else 1), max_steps=(20 if SMOKE else -1),
                learning_rate=2e-4, lr_scheduler_type="cosine", warmup_ratio=0.03,
                bf16=True, logging_steps=10, save_steps=300, save_total_limit=2,
                gradient_checkpointing=True, gradient_checkpointing_kwargs={"use_reentrant": False},
                max_length=512, packing=False, optim="paged_adamw_8bit",
                dataset_text_field="text", report_to="none")
try:
    trainer = SFTTrainer(model=model, train_dataset=ds, peft_config=lora, args=cfg, processing_class=tok)
except TypeError:
    trainer = SFTTrainer(model=model, train_dataset=ds, peft_config=lora, args=cfg, tokenizer=tok)

print("CUDA mem before train (MB):", round(torch.cuda.memory_allocated() / 1e6), flush=True)
trainer.train()
trainer.save_model(os.path.join(OUTDIR, "final"))
print(f"SAVED adapter -> {OUTDIR}/final", flush=True)

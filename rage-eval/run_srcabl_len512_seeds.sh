#!/bin/bash
# Two extra training seeds (1, 2; the main arms use the trainer default 42) for the
# gemini-2.5-flash and qwen3-235b source arms, then the 6-conversation x 4-sample
# evaluation of the 8 adapters (eval_persist_multi.py -> srcabl_len512/<arm>.jsonl).
# Same recipe as the main arms: train_frac.py, FRAC=1, 1 epoch.
set -e
cd /workspace/rage
ARMS=""
for spec in gemsrc:persist_sft_data_gemsrc.jsonl gemsrc_sustained:persist_sft_data_gemsrc_sustained.jsonl \
            midsrc:persist_sft_data_midsrc.jsonl midsrc_sustained:persist_sft_data_midsrc_sustained.jsonl; do
  name=${spec%%:*}; data=${spec#*:}
  for seed in 1 2; do
    out=ft_srcabl_len512_${name}_s${seed}
    if [ ! -f $out/final/adapter_model.safetensors ]; then
      echo "=== train $out ($data, seed $seed)"
      DATA=$data FRAC=1.0 EPOCHS=1 SEED=$seed OUTDIR=/workspace/rage/$out venv/bin/python train_frac.py
    fi
    ARMS="$ARMS${ARMS:+,}${name}_s${seed}=$out"
  done
done
echo "=== eval $ARMS"
ARMS="$ARMS" venv/bin/python eval_persist_multi.py
echo SEEDS_ALLDONE

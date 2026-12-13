#!/bin/bash
# Pooled reverting-source arm (gpt-4o-mini + gpt-5.4-mini + gemini-2.5-flash, 706
# examples, build_source_pooled.py), same recipe as run_srcabl_len3072.sh (max_length 3072,
# seed 42, 1 epoch), same evaluation -> srcabl_len3072/revsrc.jsonl. Adapter ft_srcabl_len3072_revsrc.
set -e
cd /workspace/rage
if [ ! -f ft_srcabl_len3072_revsrc/final/adapter_model.safetensors ]; then
  DATA=persist_sft_data_revsrc.jsonl FRAC=1.0 EPOCHS=1 MAXLEN=3072 OUTDIR=/workspace/rage/ft_srcabl_len3072_revsrc venv/bin/python train_frac.py
fi
OUTSUB=srcabl_len3072 ARMS="revsrc=ft_srcabl_len3072_revsrc" venv/bin/python eval_persist_multi.py
echo REVSRC_ALLDONE

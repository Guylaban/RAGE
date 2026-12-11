#!/bin/bash
# Train every Fig. 5 arm with max_length 3072, which fits every training example
# (longest: 2,544 tokens, qwen3-235b), then the 6-conversation x 4-sample evaluation
# (eval_persist_multi.py -> srcabl_len3072/<arm>.jsonl). Recipe: train_frac.py, seed 42,
# 1 epoch; dose arms = FRAC of persist_sft_data.jsonl. Adapters ft_srcabl_len3072_<arm>.
set -e
cd /workspace/rage
ARMS=""
for spec in dose_0.1:persist_sft_data.jsonl:0.1 dose_0.25:persist_sft_data.jsonl:0.25 \
            dose_0.5:persist_sft_data.jsonl:0.5 dose_1.0:persist_sft_data.jsonl:1.0 \
            midsrc:persist_sft_data_midsrc.jsonl:1.0 midsrc_sustained:persist_sft_data_midsrc_sustained.jsonl:1.0 \
            attnsrc:persist_sft_data_attnsrc.jsonl:1.0 \
            gemsrc:persist_sft_data_gemsrc.jsonl:1.0 gemsrc_sustained:persist_sft_data_gemsrc_sustained.jsonl:1.0; do
  IFS=: read name data frac <<< "$spec"
  out=ft_srcabl_len3072_${name}
  if [ ! -f $out/final/adapter_model.safetensors ]; then
    echo "=== train $out ($data, FRAC $frac, max_length 3072)"
    DATA=$data FRAC=$frac EPOCHS=1 MAXLEN=3072 OUTDIR=/workspace/rage/$out venv/bin/python train_frac.py
  fi
  ARMS="$ARMS${ARMS:+,}${name}=$out"
done
echo "=== eval $ARMS"
OUTSUB=srcabl_len3072 ARMS="$ARMS" venv/bin/python eval_persist_multi.py
echo SRCABL_LEN3072_ALLDONE

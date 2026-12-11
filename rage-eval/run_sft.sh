#!/bin/bash
# Step 1 of the fine-tuning section: train the single-turn antagonist (Qwen2.5-3B-Instruct,
# QLoRA) on sft_data.jsonl with train_antagonist.py (seed 42, 1 epoch, max_length 512) into
# antagonist_out, then run its two evaluations:
#   eval_antagonist.py  18 cells x 4 probes, base vs fine-tuned          -> eval_gen.jsonl
#   sft_multiturn.py    10-turn script, persistent/one-shot, 5 reps      -> sft_multiturn_gen.jsonl
# The generations are then scored by judge_sft_step1.py and plotted by build_fig_sft.py.
# An existing adapter is not retrained.
# Usage: [PYTHON=python] bash run_sft.sh
# Paper: Section 'Reversing single-turn softening'; Fig. S6 (fig:sft)
set -e
cd "$(dirname "$0")"
PY=${PYTHON:-python}
if [ ! -f antagonist_out/final/adapter_model.safetensors ]; then
  DATA=sft_data.jsonl OUTDIR=antagonist_out $PY train_antagonist.py
fi
ADAPTER=antagonist_out/final OUT=eval_gen.jsonl $PY eval_antagonist.py
ADAPTER=antagonist_out/final OUT=sft_multiturn_gen.jsonl $PY sft_multiturn.py
echo SFT_ALLDONE

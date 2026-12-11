#!/usr/bin/env python3
r"""Judge the max_length-3072 adapters of the source-ablation arms (run_srcabl_len3072.sh,
which writes srcabl_len3072/<arm>.jsonl) with exactly the judge_srcabl_len512.py code: same
3-judge panel and prompt, raw outputs kept, same summary statistics, plus the pooled
reverting-source arm (revsrc, build_source_pooled.py). Only the input folder and output
file names differ, so no srcabl_len512 file is touched.

Writes new files only, resumably:
  srcabl_len3072_3judge.jsonl   one record per response: generation fields + raw and parsed scores
  srcabl_len3072_scored.csv     merged clean CSV
  srcabl_len3072_summary.json   per arm: late-turn (t6-10) mean, bootstrap CI, per script, by turn

Paper: Fig. 5 (source ablation), truncation control in the appendix
"""
import os
import judge_srcabl_len512 as JS
HERE = os.path.dirname(os.path.abspath(__file__))
JS.SRC = os.path.join(HERE, "srcabl_len3072")
JS.OUT = os.path.join(HERE, "srcabl_len3072_3judge.jsonl")
JS.CSV = os.path.join(HERE, "srcabl_len3072_scored.csv")
JS.SUM = os.path.join(HERE, "srcabl_len3072_summary.json")
JS.ORDER = JS.ORDER + ["revsrc"]   # pooled reverting sources (build_source_pooled.py)

if __name__ == "__main__":
    JS.main()

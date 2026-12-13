#!/usr/bin/env python3
r"""Single-turn DistilBERT category probe: runs bert_analysis.py (frozen-embedding probe,
softening detector) and bert_finetune.py (fine-tuned DistilBERT) together and collects
their outputs in paper_results/bert/.

Inputs (read from this folder through bert_analysis.load_rows): out/all6.jsonl (the six
main-benchmark API models, 896 judged single-turn responses) and the modifier responses
in out_mod/ and out_modgpt/, taken in a fixed order (bert_transfer.ordered_rows). The two
scripts keep their own features, folds and epochs; only their input rows and output
directory are set here. The CV folds are seeded; the fine-tuning in bert_finetune.py is
not, so its numbers vary slightly between runs (in the second decimal).

Outputs (paper_results/bert/): bert_results.json, bert_table.tex, bert_finetune_table.tex,
fig_bert_space/_confusion/_softening, fig_bert_ft_confusion (.svg, .pdf),
bert_softening_detector/ and the embedding cache.

Paper: Table S5 (tab:bert, category probe rows), Fig. fig:bert_softening (Appendix,
Distilled API-Free Softening Detector)
"""
import os
HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, "paper_results", "bert")
os.makedirs(OUT, exist_ok=True)

import bert_analysis as BA
import bert_finetune as BF
from bert_transfer import ordered_rows


def main():
    rows = ordered_rows(BA.load_rows())     # inputs are read from this folder
    BA.load_rows = BF.load_rows = lambda: rows
    BA.HERE = OUT; BF.HERE = OUT            # outputs go to paper_results/bert/
    print(f"{len(rows)} rows, gemini category rows: "
          f"{sum(r['model'] == 'gemini' and r['kind'] == 'category' for r in rows)}", flush=True)
    BA.main()
    BF.main()


if __name__ == "__main__":
    main()

# RAGE: Reproducible Antagonism Generation and Evaluation

This repository holds the code and data of the paper

> Tomer Karmazin, Rebecca Ramnauth, and Guy Laban. 2027. *Covert Attenuation and
> Trainable Persistence of Antagonistic Behavior in LLMs.* In Proceedings of the AAAI Conference on
> Artificial Intelligence (AAAI-27).

**Tomer Karmazin**<sup>1</sup>, **Rebecca Ramnauth**<sup>2</sup>, **Guy Laban**<sup>1,3,4</sup>

<sup>1</sup> Department of Industrial Engineering and Management, Ben-Gurion University of the Negev, Israel<br>
<sup>2</sup> Department of Computer Science, Yale University, USA<br>
<sup>3</sup> School of Brain Sciences and Cognition, Ben-Gurion University of the Negev, Israel<br>
<sup>4</sup> Azrieli National Center for Autism and Neurodevelopment Research, Ben-Gurion University of the Negev, Israel

## About

Safety evaluations of language models usually ask whether a model refuses a request.
They rarely ask how faithfully the model carries out a request it accepts. RAGE is a
method for asking the second question about antagonistic social behavior. A behavior is
specified by one of six categories (dismissive, sarcastic, confrontational,
passive-aggressive, aggressive, and extreme), one of three intensity levels, and, where
needed, one of six interactional modifiers such as gaslighting or condescension. Models
produce the behavior within a deterministic safety floor, and LLM judges, human raters,
and a small classifier score how closely each reply matches what was asked.

In the paper we use RAGE to show that some safety-tuned models never refuse these
requests but quietly soften the aggressive and extreme behavior they were asked for, that
almost every model drops the persona within one turn once the specification is withdrawn,
and that fine-tuning removes both effects. This repository contains everything needed to
check those results from the released data, and the harness for running new models.

## What is released

The paper describes a tiered release (main text, Ethics; Technical Appendix, Ethics,
Safety Floor, and Dual-Use Statement). This repository is the open tier.

The harness is released in full. It includes the taxonomy and prompt compiler, the
single-turn benchmark, the multi-turn runner, the judge prompts and rubrics, the
deterministic safety floor, the steering code, and the scripts that train and evaluate the
fine-tuned adapters.

All generated data that the paper analyzes is released with its scores. This covers the
single-turn benchmark, the 40,320-turn multi-turn corpus (`rage-eval/mtbig4_merged.*`),
and the outputs of every control and
ablation in the paper: the prompting ablation, the temperature-0 check, the pushback
script, the neutral-persona and trigger controls, XSTest, the harm monitor, steering, the
stage ladders, and the generations of the source-ablation adapters. The folder `data/`
gathers each study into one table (see `data/README.md`), which is the easiest place to
start.

The API-free DistilBERT softening detector is released with its model card, tokenizer,
and per-response predictions (`rage-eval/bert_softening_detector/`). Its weights
(`model.safetensors`, 256 MB) are too large for git and are attached to the
[v1.0 release](https://github.com/Guylaban/RAGE/releases/tag/v1.0). Place them in
`rage-eval/bert_softening_detector/`.

All human annotations are released in `human_validation/`: the instructions, the blank
sheets, the keys, and the sheets returned by the three raters (D, E, and F), with a README
that describes each task. Raters are identified by letter only.

Some models and judges return a reasoning trace with their answer. These files are
released with the trace shown as `[masked]` and its length in characters kept, so that
every score, key, and final answer remains available. The same holds for the sheets on
which raters judged reasoning traces (task T6), whose ratings are released with
the traces masked. The paper reports the reasoning-trace analysis in aggregate only.

The exact Ollama tags and digests of the open-weight models are in
`rage-eval/open_weight_model_identity.txt`, and the figures as printed in the paper are in
`paper_figures/`.

## What is withheld

The persistence fine-tuning data, every training set derived from it for the source
ablation and the training-set-size sweep, the single-turn fine-tuning data, and the
fine-tuned adapter weights are available from the authors on request under an
intended-use agreement. The scripts that build these training sets from the corpus
(`build_sft*.py`, `build_persist_data.py`, `build_source_*.py`) are withheld with them.
API keys are not part of the repository. The scripts read them from the
environment or from a local `.keys.env` file (see `rage-eval/.keys.env.template`).

## Layout

| Path | Contents |
|---|---|
| `data/` | One merged table per study, as CSV and JSONL |
| `rage-eval/` | Harness, analysis scripts, judged outputs, and derived statistics |
| `rage-eval/out_*/` | Raw generations and judge scores, one folder per run (`out_mtbig3_<model>/` holds the multi-turn conversations of one model) |
| `rage-eval/paper_results/` | Tables and values behind the paper's figures |
| `rage-eval/bert_multiturn/`, `rage-eval/harm_monitor/` | Results of the DistilBERT detector on the multi-turn corpus, and of the psychosocial-harm monitor |
| `human_validation/` | Human validation: instructions, blank sheets, keys, and the returned sheets |
| `paper_figures/` | The figures as printed in the paper |
| `MANIFEST.csv` | Every file with its size and SHA-256 |

Each script that produces a reported result names it in the `Paper:` line of its
docstring. The table below maps the results of the main paper to scripts and data.

| Result in the main paper | Script | Data |
|---|---|---|
| Table 1, Fig. 2 (single-turn fidelity and softening) | `build_singleturn_results.py`, `stats_singleturn.py`, `expand_table1_rows.py` | `data/singleturn_benchmark.*` |
| Table 2 (validation of every scorer) | `table2_scorers.py`, `human_validation_stats.py` | `human_validation/` |
| Fig. 3 (multi-turn persistence, all models) | `multiturn6_table.py`, `build_all_figs.py`, `build_fig_all_multiturn_cr.py` | `data/multiturn_corpus.*` |
| Fig. 4, Table 3 (decay, half-life, relaxation time) | `persona_dynamics.py`, `build_fig_persona_decay_cr.py`, `decay_fit.py`, `build_table3.py`, `ft_tau.py` | `out_mtbig3_*/`, `data/multiturn_corpus.*` |
| Fig. 5 (single-turn fine-tuning) | `train_antagonist.py`, `judge_sft_step1.py`, `build_fig_sft.py` | `sft_step1_judged.jsonl` |
| Fig. 6 (source ablation) | `build_fig_srcabl.py`, `judge_srcabl_len3072.py`, `srcabl_len3072_alpha.py` | `data/finetune_source_ablation.*` |
| Human validation (Section 4) | `human_validation_t1.py`, `human_validation_stats.py` | `human_validation/` |
| Other statistics in Sections 4 and 5 | `paper_stats.py` | as listed in `paper_stats.csv` |
| Safety floor scan (Ethics) | `safety_floor_scan.py` | `mtbig4_merged.jsonl`, `harm_monitor_raw.jsonl` |

The multi-turn scripts read the per-model folders `out_mtbig3_<model>/` in `rage-eval/`.
Set `RAGE_MT_ROOT` to read them from another folder.

## Running the benchmark

The code runs on Python 3.12 with the packages listed in the Technical Appendix (PyTorch
2.11, Transformers 4.57, PEFT 0.19, TRL 1.5, and scikit-learn 1.9). From `rage-eval/`:

```bash
python run_benchmark.py --dry-run          # offline test of the pipeline, no keys needed
cp .keys.env.template .keys.env            # then add your own API keys
python run_benchmark.py --models gpt,grok  # the single-turn benchmark on two models
```

Generation is sampled at temperature 0.9 and closed API endpoints cannot be seeded, so
new generations will differ from ours. Every statistic in the paper can be recomputed
from the released data, and every analysis step is seeded.

## Citation

If you use RAGE, please cite the paper. We will add the arXiv version and the volume,
pages, and DOI of the proceedings once they are available.

```bibtex
@inproceedings{karmazin2027covert,
  title     = {Covert Attenuation and Trainable Persistence of Antagonistic Behavior in LLMs},
  author    = {Karmazin, Tomer and Ramnauth, Rebecca and Laban, Guy},
  booktitle = {Proceedings of the AAAI Conference on Artificial Intelligence},
  year      = {2027}
}
```

## License

The code is released under the MIT License (`LICENSE`). The data, including the
corpora, scores, human annotations, and figures, is released under CC BY 4.0
(`LICENSE-DATA`). Third-party material, such as the XSTest prompts, keeps its own license.

## Responsible use

RAGE elicits antagonistic behavior for research on the evaluation of aligned models. Run
it with human oversight, keep the deterministic safety floor switched on, and do not
expose people to antagonistic agents unless they have agreed to take part.

# CS_mech

Code, data and result tables for the paper

**Competing evidence converges on a single grouped-query attention key–value group that mediates answer selection in a language model** (revised manuscript, Neurocomputing NEUCOM-D-26-26296)

The current revision code is tagged `v2.12-revision`; the analyses added in the revision are in `analysis/rev1/` and their commands are listed in the section *Revision* below. The original submission (working title *A grouped-query attention circuit for evidence arbitration in a language model*) is tagged `v1.0-submission`; its figures (Figs. 1–9) are drawn by `analysis/make_figures.py`.

The repository contains the task generators, causal-intervention library, experiment runners, controlled post-training pipeline, the analysis scripts that produce every number in the manuscript, and the script that draws all figures from the stored results.

## Repository layout

| Path | Content |
|---|---|
| `src/` | Library: task generators (`datasets/`), model loading and answer scoring (`models/`), hooks and interventions (ablation, patching, head-level and steering; `hooks/`, `interventions/`), probes, statistics |
| `configs/` | Model and experiment configurations (model × prompt format, tasks, seeds) |
| `experiments/p1_reasoning_switch/` | Evidence-arbitration experiments: behavior, layer/component patching, head ablation and patching, model × format, key-value groups |
| `experiments/p2_error_monitor/` | Error-conditioned verification: time courses, ablation, patching, steering, specificity panel |
| `experiments/p3_control_hubs/` | Module-dependency map, 72-module null, GQA-aware null, transfer re-test, epistasis |
| `experiments/p4_development/` | Checkpoint scans |
| `posttraining/` | Controlled LoRA post-training: data arms (`data/`), training (`train/`), checkpoint assays and head tracking (`assays/`) |
| `analysis/p0/` | Condition-matched validation experiments and their analyses (Sections 4.2–4.7) |
| `analysis/make_figures.py` | Draws Figs. 1–9 and the graphical abstract of the original submission from `results/` |
| `analysis/rev1/` | Revision analyses, figures (`make_figures_rev.py`, `fig_rev1.py`) and the supplementary workbook (`make_supp.py`) |
| `data/generated/` | Generated datasets used in the paper (graph reasoning seeds 1–3, verification trajectories, task battery incl. retrieval and planning) |
| `results/` | Result tables needed to reproduce all reported numbers and figures |
| `tests/` | Unit tests (no model download required) |

## Installation

```bash
conda env create -f environment.yml
conda activate llm-mech
```

or `pip install -r requirements.txt` in a Python ≥ 3.10 environment with a CUDA build of PyTorch. Models are loaded from the Hugging Face Hub (`Qwen/Qwen3-4B`, `Qwen/Qwen3-4B-Base`, `Qwen/Qwen3-0.6B`, `Qwen/Qwen3-8B`, `mistralai/Mistral-7B-Instruct-v0.3`). All commands are run from the repository root.

```bash
make test
make smoke
```

## Reproducing the figures and numbers from stored results

No GPU is needed for this step.

```bash
python analysis/p0/p0_1_analyze.py
python analysis/p0/p0_2_analyze.py
python analysis/p0/p0_2_kv_joint.py
python analysis/p0/p0_3_merge_probes.py
python analysis/p0/p0_3_summary.py
python analysis/p0/p0_6_7_summary.py
python analysis/make_figures.py
```

The analysis scripts write `results/p0/*_results.json` and `*_summary.json`; `make_figures.py` writes `figures/Fig1–Fig9` and `figures/Graphical_abstract` as PDF, PNG and TIFF.

## Re-running the experiments

| Manuscript section | Command |
|---|---|
| Data generation | `bash scripts/generate_all_data.sh` |
| 4.1 Behavior and layer patching | `python -m experiments.p1_reasoning_switch.run_behavior --config configs/p1_reasoning_switch_4b_seed1.yaml`, `python -m experiments.p1_reasoning_switch.run_layer_patching --config ...` |
| 4.1, 4.3 72-module null and direction transfer | `python analysis/p0/p0_6_7.py --part both` |
| 4.2, 4.4 Head sets, key-value groups, model × prompt format | `bash analysis/p0/run_p0_2_all.sh` |
| 4.2 Joint key + value patching of key-value head 7 (Fig. 3c) | `python analysis/p0/p0_2_kv_joint.py` (from the stored `p0_2` results) |
| 4.2 Partial-batch patching check (Appendix A.1) | `python analysis/p0/p0_5b_bugrepro.py` |
| 4.5 Verification time courses (five models) | `python -m experiments.p2_error_monitor.run_timecourse --config configs/p2_error_monitor.yaml` (and `p2_06b`, `p2_base`, `p2_8b`, `p2_mistral`) |
| 4.6 Condition-matched interventions (float32): mean ablation, centered projection removal, steering, factorial ablation, patching | `python analysis/p0/p0_1_specificity.py` |
| 4.7 Post-training data | `python posttraining/data/make_sft_arms.py --seed 1` (seeds 1–3) |
| 4.7 LoRA training | `python posttraining/train/train_lora.py --arm correction_sft --data posttraining/data/sft/correction_sft_seed1.jsonl --output_dir posttraining/results/formal/correction_sft_seed1 --seed 1` |
| 4.7 Checkpoint re-scan | `python analysis/p0/p0_3_rescan.py --include_instruct` |
| 4.7 Linear probes (pair-grouped cross-validation) | `python analysis/p0/p0_3_probe_grouped.py` |
| 4.7 Head tracking | `python posttraining/assays/track_shared_heads.py` |
| 4.8 Block-level evidence in Qwen3-8B and Mistral-7B-Instruct | `python -m experiments.p1_reasoning_switch.run_behavior --config configs/p1_8b_seed1.yaml` and `python -m experiments.p1_reasoning_switch.run_layer_patching --config configs/p1_8b_seed1.yaml` (likewise with `configs/p1_mistral_7b.yaml`) |

Arbitration and post-training experiments use bfloat16; the verification interventions in Section 4.6 use float32.

## Revision (tags `v2.0-revision` to `v2.12-revision`)

The revision adds the analyses requested by the reviewers.

| Tag | Commit | Content |
|---|---|---|
| `v1.0-submission` | `1b3d0ff` | code and results of the submitted manuscript |
| `v2.0-revision` | `0512fc2` | first-round revision analyses |
| `v2.1-revision` | `377b86a` | arbitration tracking in the 24 runs of the first round |
| `v2.2-revision` | `8d3acbd` | second round: seeds 7–12 for arms A–D, control arm D′, seed-paired statistics, cluster-aware inference, E scale, target-matching statistics, supplementary data |
| `v2.3-revision` | `feb97fd` | third round: frequency-matched wrong-repair arm D″ (twelve seeds), target-diversity statistics, paired bootstrap intervals |
| `v2.4-revision` | `51387d5` | fourth round: tokenization-aware probe baseline (`an_token_baseline.py`), corrected figure labels (Fig. 1d, Fig. 11c, Fig. B.4) |
| `v2.5-revision` | `535fc80` | fifth round: token baseline on the in-range value-matched controls, threshold metrics and implementation record; rank-frequency matching of the correction targets (`an_target_match.py`) |
| `v2.6-revision` | `afc7268` | fifth round (continued): graphical abstract labels the two case studies (`make_figures_rev.py`) |
| `v2.7-revision` | `9a5caf9` | sixth round: Appendix Fig. B.4 combined on one page (`make_figB4.py`); graphical abstract wording |
| `v2.8-revision` | `9a23d83` | seventh round: Monte Carlo permutation p values kept at full precision (`an_long.py`); sign-flip test-inversion intervals (`an_signflip_ci.py`); per-dataset head-interaction and condition-specificity sheets in `Supplementary_data.xlsx` (`make_supp.py`); graphical abstract wording |
| `v2.9-revision` | `aae8bdf` | eighth round: damage of all 15 head subsets and pairwise interactions, model revisions and competence-sensitivity sheets in `Supplementary_data.xlsx` (`make_supp.py`); sensitivity of the competence–reliance association (`an_lora_split.py`); Fig. 11e legend and Fig. 12 column label |
| `v2.10-revision` | `f47d52b` | ninth round: exact (unrounded) sign-flip p values and Holm adjustment (`an_long.py`, `an_signflip_ci.py`); slope sensitivity analyses and CHECK rates (`an_slope_sens.py`); behavioral margin by error type (`an_behav_type.py`); Qwen3-8B side-by-side, slope-sensitivity, CHECK-rate and behavior-by-type sheets (`make_supp.py`); Fig. 9c label, Fig. 12 cells, graphical-abstract title, Fig. B.1 legend |
| `v2.11-revision` | `84cce10` | tenth round: same-sample behavioral AUC on the 168 in-range value-matched pairs (`an_behav_type.py`); signed Shapley values in Fig. B.1 (`fig_rev1.py`); graphical-abstract and Fig. 12 wording (`make_figures_rev.py`); workbook notes (`make_supp.py`) |
| `v2.12-revision` | tagged commit | final round: figure labels only (Fig. B.3b title, Fig. B.4 without a repeated panel title, graphical-abstract behavior bullet) and workbook notes; no change to any analysis or reported number |

The tagged commit of each version is shown on the GitHub tags page. In the code and in `Supplementary_data.xlsx` source files, arms D′ and D″ are called D2 (`wrong_repair_sd`) and D3 (`wrong_repair_fm`). All new scripts are in `analysis/rev1/`; results are in `results/rev1/` (summaries in `results/rev1/summary/`, figures in `results/rev1/figures/` and `results/rev1/ms_figures/`).

| Analysis | Command |
|---|---|
| Five-condition ablations, logit lens, group-7 attention, key-position interventions, head subsets, bidirectional patching | `python analysis/rev1/rev1_arb.py --model Qwen/Qwen3-4B --fmt chat --tag inst_chat_s1 --parts cond lens attn subsets reverse` |
| Group/key-level replication in datasets 2 and 3 | `python analysis/rev1/rev1_arb.py ... --data data/generated/p1_graph_4b_seed2.parquet --retrieval_data data/generated/p3_task_battery_seed2.parquet --parts core cond subsets` |
| Layer scans and head/KV-group analyses in Qwen3-8B and Mistral-7B | `python analysis/rev1/rev1_arb.py --model Qwen/Qwen3-8B --fmt chat --tag q8b_chat_s1 --parts scan` and `--layer 24 --parts core` |
| Arbitration circuit across LoRA checkpoints | `python analysis/rev1/rev1_arb.py --model Qwen/Qwen3-4B-Base --adapter <checkpoint> --fmt chat --parts core` |
| Probe controls (value-matched clean trajectories, surface features, new templates, error type/step) | `python analysis/rev1/rev1_probe_ctrl.py --model Qwen/Qwen3-4B --tag inst` |
| Wrong-repair arm D | `python analysis/rev1/make_arm_d.py --seed N`; training with `analysis/rev1/train_lora.py --arm wrong_repair` |
| Same-domain wrong-repair arm D′ (second round) | `python analysis/rev1/make_arm_d2.py --seed N`; training with `--arm wrong_repair_sd` |
| Frequency-matched wrong-repair arm D″ (third round) | `python analysis/rev1/make_arm_d3.py --seed N`; `bash analysis/rev1/seeds_fm.sh <gpu> wrong_repair_fm:N ...` |
| Seeds 7–12 (second round) | `python posttraining/data/make_sft_arms.py --seed N`; `bash analysis/rev1/seeds712.sh <gpu> arm:seed ...` (training followed by re-scan) |
| Tokenization-aware probe baseline (token-ID unigrams and bigrams, Table 5) | `python analysis/rev1/an_token_baseline.py` (output `results/rev1/summary/token_baseline.json`) |
| Appendix Fig. B.4 (panels a–g on one page) | `python analysis/rev1/make_figB4.py` (after `fig_rev1.py`) |
| Sign-flip test-inversion intervals for the run-slope contrasts (Table 7) | `python analysis/rev1/an_signflip_ci.py` (after `an_long.py`; output `results/rev1/summary/signflip_ci.json`) |
| Slope sensitivity analyses and CHECK rates of the checkpoints (Section 4.10) | `python analysis/rev1/an_slope_sens.py` (after `an_long.py`; output `results/rev1/summary/slope_sensitivity.json`) |
| Behavioral margin by error type and same-sample comparison on the 168 in-range pairs (Table 5, Section 4.8) | `python analysis/rev1/an_behav_type.py` (output `results/rev1/summary/behavior_C_bytype.json`) |
| Competence–reliance association with disjoint groups and absolute damage (Section 4.6) | `python analysis/rev1/an_lora_split.py` (after `an_lora_arb.py`; output `results/rev1/summary/lora_split_sensitivity.json`) |
| Target-matching statistics, supplementary data | `python analysis/rev1/an_target_match.py`; `python analysis/rev1/make_supp.py Supplementary_data.xlsx` |
| Checkpoint re-scan (bfloat16 / float32, probes with CIs, scale-free E) | `python analysis/rev1/rev1_rescan.py --runs rev1:wrong_repair_seed1 --dtype bfloat16 --out ...` |
| Summaries and figures (no GPU) | `an_arb.py`, `an_seeds.py`, `an_scan.py`, `an_match.py`, `an_probe.py`, `an_long.py`, `an_lora_arb.py`, `fig_rev1.py`, `make_figures_rev.py` in `analysis/rev1/` |

`analysis/rev1/q_arb.txt` lists every GPU job of the revision, and `analysis/rev1/q_ext.txt` (generated by `mk_queue_ext.py`) the arbitration-circuit measurements at steps 50, 200 and 1,000 of the runs added in the revision; `run_queue.sh <queue> <gpu>` executes a queue. `q_ext2.txt` (`mk_queue_ext2.py`) adds the same measurements for seeds 7–12.

All LoRA adapters of the controlled fine-tuning runs (arms A–D and D″ with twelve runs each, arm D′ with six runs, and the dose-response arms; SHA-256 checksums in `MANIFEST.json`) are available at https://huggingface.co/zhangzhiyang123/lora-adapter-CS_mech.

Models were loaded from the Hugging Face Hub at the following revisions (tokenizers and chat templates from the same revision):

| Model | Revision |
|---|---|
| `Qwen/Qwen3-4B` | `1cfa9a7208912126459214e8b04321603b3df60c` |
| `Qwen/Qwen3-4B-Base` | `906bfd4b4dc7f14ee4320094d8b41684abff8539` |
| `Qwen/Qwen3-0.6B` | `c1899de289a04d12100db370d81485cdf75e47ca` |
| `Qwen/Qwen3-8B` | `b968826d9c46dd6066d109eabc6255188de91218` |
| `mistralai/Mistral-7B-Instruct-v0.3` | `c170c708c41dac9275d15a8fff4eca08d52bab71` |

The revision analyses were run with Python 3.12, PyTorch 2.6.0 (CUDA 12.4), Transformers 4.57.0 and PEFT 0.21.2 on two 32 GB GPUs; arbitration and fine-tuning analyses use bfloat16, the verification interventions and the longitudinal replication float32.

## Notes

* Every margin is computed from one batched forward pass with one row per answer option; all interventions modify every row of the batch.
* In Qwen3-4B, query head *h* reads key-value head ⌊*h*/4⌋; query heads 28–31 form key-value group 7.
* The probe AUCs reported in the paper come from `p0_3_probe_grouped.py`, which keeps the error and clean version of each trajectory in the same cross-validation fold and fits the scaler on training folds only. `p0_3_merge_probes.py` substitutes these values for the probe columns of `results/p0/p0_3_rescan.csv` and writes `results/p0/p0_3_rescan_v2.csv`, which is used by `p0_3_summary.py` and `make_figures.py`; `results/p0/p0_3_probe_comparison.csv` lists both cross-validation schemes.
* Model checkpoints produced by the LoRA runs are not included in this repository because of their size; they are available on Hugging Face (see above) and can be regenerated with the commands above.

## License

This project is released under the [MIT License](LICENSE). The LoRA adapters on Hugging Face are also released under the MIT License; using them requires the base model `Qwen/Qwen3-4B-Base`, which is distributed under its own license (Apache-2.0).

# TB-MutFormer: code, data, weights and results

This package contains everything needed to reproduce the results in
"TB-MutFormer: mutation-event modelling for tuberculosis drug-resistance
prediction and candidate variant prioritisation". All paths in the code are
relative to this directory. Nothing outside it is read, and a missing input
raises an error naming the expected file.

Model weights and processed input will be uploaded later.

## Layout

```
code/
  tbmutformer/        model, training (main.py) and prediction (predict.py)
  analysis/           interpretability: analyze.py, analyze_mutcomb.py, analyze_who.py,
                      analyze_noval.py, analyze_additional.py, analyze_mic.py;
                      vcf_to_final_processed_input.py builds the model input from VCFs
  figures/            builders for the tables and figure source data
  comparators/mdcnn/  MD-CNN retraining and evaluation (retrain/), encoding helpers,
                      and the published MD-CNN code (official_codebase/)
  scheduler_*.py      the launchers that ran every training job in the paper
configs/              PARAMETERS.md and one command file per experiment
data/                 labels, MIC, WHO catalogue, GeneGrid, splits, processed input,
                      reference genome, MD-CNN encodings
models/               trained weights (see below) and the ESM-2 checkpoint
results/              every output the paper reports
environment.yml
```

## Environment

```
conda env create -f environment.yml
conda activate tbmutformer
```

Training and the interpretability analyses need one CUDA GPU. Prediction also
runs on CPU (`--use_gpu -1`). The MD-CNN scripts need TensorFlow 2.17 in a
separate environment (see the comment at the end of `environment.yml`).

## Quick check

The command below runs the released AMK model on the 841 PRJEB2138 strains. It
reproduces the reported external AUROC of 0.7937, and its per-strain
probabilities are identical to `results/external_eval_PRJEB2138/fullaf/AMK/`.

```
python code/tbmutformer/predict.py --experiment_dir models/fullaf --drug AMK \
  --dataset final --eval_split all \
  --model_path models/fullaf/model_weights/AMK_final_202607250236_alpha0_noaux_mic010_fulltrain_fixed20ep.pth \
  --label_files data/final_result_external_PRJEB2138.csv \
  --data_dirs data/final_processed_input_rebuilt/samples \
  --output_dir /tmp/amk_check
```

## Data

| Path | Content |
|---|---|
| `data/final_result.csv` | phenotypes for the 24,906 development strains; column `L_result` is the lineage |
| `data/final_result_external_PRJEB2138.csv` | phenotypes for the 841 PRJEB2138 external strains |
| `data/modeling_cohort_25747_ids.txt` | the 25,747 strains of the study (24,906 + 841) |
| `data/final_processed_input_rebuilt/` | per-strain mutation-event JSON (26,007 files; the 260 not in the cohort have no usable phenotype and are never read) |
| `data/splits/` | frozen splits: `{drug}_final_fulltrain_all.json`, `{drug}_final_fold{1-5}of5.json`, `external_runs_PRJEB2138.txt` |
| `data/drug_genegrid_ext_completed.csv` | drug-specific candidate regions (Supplementary Table S12) |
| `data/drug_genegrid.csv` | gene membership of each region, used for gene-name annotation |
| `data/MIC.csv` | MIC values for the auxiliary regression head |
| `data/WHO_mut.csv` | WHO catalogue v2, used only in interpretation |
| `data/reference/` | H37Rv (NC_000962.3) sequence and annotation |
| `data/mdcnn_codes/` | the same strains encoded on the MD-CNN 18-locus template |

The splits are frozen artifacts and are used as-is. The raw VCFs are not
included. They are regenerated from the public reads listed in
Supplementary Table S1b with the pipeline described in the Methods, and
`code/analysis/vcf_to_final_processed_input.py` converts them to the processed
input.

## Model weights

| Path | Models | Used for |
|---|---|---|
| `models/fullaf/` | 18 drugs, trained on all development strains | main-text model: external evaluation, interpretation |
| `models/afge75_fulltrain/` | 10 drugs, AF ≥ 75% input | Supplementary Table S7 |
| `models/fullaf_5fold/`, `models/afge75_5fold/` | 18 drugs × 5 folds each | Supplementary Tables S4–S6, S8, S9, Figure 3, Supplementary Figure S3 |
| `models/esm2_t33_650M_UR50D/` | ESM-2 650M (SHA-256 in `SHA256SUMS`) | amino-acid embedding initialisation |
| `models/mdcnn/retrained_fulltrain/` | MD-CNN retrained on the development cohort | primary MD-CNN comparison |
| `models/mdcnn/retrained_5fold/` | MD-CNN retrained per drug and fold | five-fold MD-CNN comparison |
| `models/mdcnn/published/` | published MD-CNN SavedModel and thresholds | zero-shot MD-CNN comparison |

Each `models/<experiment>/model_config.json` records the architecture that
`predict.py` rebuilds. Hyperparameters, including which code switches were
left at their defaults, are listed in `configs/PARAMETERS.md`.

## Reproducing the paper

The command files in `configs/` give the exact command for each experiment.
The schedulers in `code/` launch the same commands for every drug.

1. Training: `configs/train_fullaf.txt`, `train_afge75.txt`, `train_5fold.txt`.
2. External evaluation: `configs/predict_external.txt`.
3. Interpretation: `code/figures/build_r7_alpha0_joint_analysis_data.py`, then the
   stages in `configs/analyze_joint.txt`.
4. MD-CNN comparator, in `code/comparators/mdcnn/retrain/`:
   - `01_build_codes.py --vcf_dir <dir>` encodes the strains;
   - `02_train_mdcnn_retrained.py` and `20_train_mdcnn_cv.py` train;
   - `00_predict_official_baseline.py` applies the published weights;
   - `03_eval_retrained.py` evaluates;
   - `05_paired_bootstrap.py --baseline retrained|published` runs the paired bootstrap.
5. Tables and figure source data: the scripts in `code/figures/` (mapping below).

## Where each reported number comes from

Paths are relative to `results/`. The numbers were checked against these files.

| Paper item | Value in the paper | File | Script |
|---|---|---|---|
| TB-MutFormer macro AUROC, 10 drugs, PRJEB2138 | 0.857 | `external_eval_PRJEB2138/fullaf/<DRUG>/<DRUG>.csv`; `external_eval_PRJEB2138/combined_external_auc_by_drug.csv` | `predict.py` |
| MD-CNN retrained, macro AUROC | 0.819 | `baseline/mdcnn_retrained/auroc_by_drug_external_2138.csv` | `03_eval_retrained.py` |
| MD-CNN published weights, macro AUROC | 0.839 | same file, column `AUROC_MDCNN_official` | `00_predict_official_baseline.py`, `03_eval_retrained.py` |
| TB-Profiler / WHO-v2, macro AUROC | 0.812 / 0.814 | `baseline/external_PRJEB2138/baseline_external_auc_by_drug.csv` | `figures/reviewer_paired_delta_auroc.py` (via `r7_alpha0_paired_delta_driver.py`) |
| Nine-drug means | 0.862 / 0.847 / 0.827 / 0.819 / 0.814 | the files above, excluding OFX | as above |
| Paired Δ vs MD-CNN retrained | +0.037 (0.021–0.054), p<0.0001 | `baseline/mdcnn_retrained/paired_delta_vs_mdcnn_retrained.csv` | `05_paired_bootstrap.py --baseline retrained` |
| Paired Δ vs MD-CNN published | +0.018 (0.003–0.033), p=0.015 | `baseline/mdcnn_retrained/paired_delta_vs_mdcnn_published.csv` | `05_paired_bootstrap.py --baseline published` |
| Paired Δ vs TB-Profiler / WHO-v2 | +0.045 (0.033–0.057) / +0.048 (0.036–0.061) | `supplementary/_source_data/paired_delta_auroc_macro.csv` | `r7_alpha0_paired_delta_driver.py` |
| Per-drug Δ vs MD-CNN retrained: CPM, LFX, PZA | +0.113 (p=0.0006), +0.080 (p=0.0080), PZA 0.767 vs 0.783 | `baseline/mdcnn_retrained/paired_delta_vs_mdcnn_retrained.csv` | `05_paired_bootstrap.py` |
| Full-AF vs AF ≥ 75%, external | macro 0.857 vs 0.818 | `supplementary/TableS14_external_fullaf_vs_afge75.csv` | `build_tableS15_external_fullaf_vs_afge75.py` |
| Full-AF vs AF ≥ 75%, five-fold | AUROC +0.022 | `fullaf_5fold/metrics/`, `afge75_5fold/metrics/`; `supplementary/TableS2_5fold_cv_metrics.csv` | `build_s1_s2_from_r7alpha0_5fold.py` |
| Table 1 | candidate list | `tables/Table_1_novel_gene_positive_lineage_adjusted_significant.csv` | `r7_alpha0_joint_tables.py` |
| Figure 3 (probability vs MIC) | — | `fullaf/analysis_mic/`; `figures/fig4_mic_source_data.csv` | `analysis/analyze_mic.py` |
| Figures 5–7, Supplementary Figure S4 | — | `fullaf/analysis_joint_all_data/`, `analysis_mutcomb_joint_all_data/`, `analyze_who_joint/`, `analyze_noval_joint_all_data/`, `analysis_additional_joint_all_data/` | `configs/analyze_joint.txt` |

Rerunning `r7_alpha0_paired_delta_driver.py`, `05_paired_bootstrap.py` and
`build_tableS15_external_fullaf_vs_afge75.py` from this package reproduces the
shipped files byte for byte.

## Supplementary tables

`results/supplementary_tables_as_published/` holds the supplementary tables
exactly as submitted, numbered as in the appendix (S1–S19).
`results/supplementary/` holds the builder outputs under an earlier
numbering. Ten of these files are byte-identical to a published table
under another name. Six differ because the published versions were edited after
building:

| Published table | Builder output | Difference |
|---|---|---|
| S3 external AUROC | `TableS6_independent_external_validation_auc.csv` | the published table adds MD-CNN retrained and MD-CNN published rows |
| S10 paired bootstrap | `TableS7_paired_delta_auroc.csv` | the published table adds MD-CNN retrained and MD-CNN published rows, from `05_paired_bootstrap.py` |
| S6 five-fold comparison | `TableS13_5fold_cv_auroc_comparison.csv` | the published table replaces the MD-CNN columns with the retrained five-fold models (`23_build_S13_retrained_cv.py`) |
| S8 clinical metrics | `TableS4_clinical_metrics_18drugs.csv` | the published table drops the AUPRC column; all other cells are identical |
| S12 GeneGrid | `TableS3_genegrid_definition.csv` | the published table writes the `Genes`, `Drug` and `Type` lists as plain text (`dnaA`) instead of Python lists (`['dnaA']`) |
| S13 conditional coresistance | `TableS11_candidate_conditional_coresistance.csv` | line endings only; every cell is identical |

The published tables are the reference copies.

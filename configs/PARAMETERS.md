# TB-MutFormer — parameters used for the reported results

All numbers below were read from the code and configuration that produced the
results in the manuscript, not from defaults. Where a code default differs from
the value actually used, the default is shown in the "Code default" column and
the value used is in "Value used".

The recipe is identical for every drug and every experiment except where the
"Applies to" column says otherwise. Commands that reproduce each experiment are
in `train_fullaf.txt`, `train_afge75.txt`, `train_5fold.txt`,
`predict_external.txt`, and `analyze_joint.txt`.

## 1. Model architecture

| Parameter | Value used | Code default | Where set | Applies to |
|---|---|---|---|---|
| Hidden dimension | 256 | 256 | `model.py` `GeneSegmentDrugResistanceModel` | all |
| Gene encoder | 4-layer, 8-head Transformer, pre-LayerNorm, batch-first | layers 4, heads 8 | `model.py` constructor defaults | all |
| Feed-forward dimension | 1024 (4 × hidden) | 4 × hidden | `model.py` `LightweightGeneEncoder` | all |
| Feed-forward activation | ReLU (PyTorch `TransformerEncoderLayer` default) | ReLU | `model.py` | all |
| Gene-encoder dropout | **0.1** | 0.2 | `main.py` passes `dropout=0.1` at model construction | all |
| Sequence per sample | CLS + ≤510 event tokens + EOS, total ≤512 | 512 | `--sparse_gene_max_tokens 512` | all |
| Mutation-level pooling | multi-head attention, 8 heads | 8 | `--gene_pool_heads 8` | all |
| Pooling head | linear 2048→256, GELU, dropout 0.1 | — | `model.py` | all |
| Fusion activation | GELU (content, location, component fusion) | GELU | `model.py` | all |
| RBF position encoding | 512 anchors, bandwidth σ = 25.0 bp, range −500 to +5,000 bp, mode `gene_relative` | 512 / 25.0 | `config.py`, `model.py` | all |
| Nucleotide-signature embedding | 64-dimensional, multiplicatively modulated by codon-position embedding, projected to 256 | hidden // 4 | `model.py` | all |
| Lineage classes | 5 (unknown + 4) | 5 | `config.py` `num_lineages` | all |
| FiLM lineage embedding | 32-dimensional, producing a 256-dimensional scale and bias | 32 | `model.py` | all |
| Classifier | dropout → 256→128 → GELU → dropout → 128→2 | hidden_dim 128 | `model.py` | all |
| MIC regression head | 256→128→1, smooth-L1 on log2 MIC | hidden_dim 128 | `model.py` | all |
| Amino-acid embedding initialisation | ESM-2 t33 650M (1,280-d) linearly projected to 256 | `esm2` | `--aa_init esm2` | all |
| Gene-tag vocabulary | one padding class + one class per candidate gene of the drug (e.g. 19 for RIF) | — | derived per drug | all |

Dropout is 0.1 everywhere in the released model. `main.py` passes `dropout=0.1`
explicitly, and every `models/*/model_config.json` records `"dropout": 0.1`.
The 0.2 default in the `model.py` constructor is never reached. The appendix
sentence "dropout of 0·1³" ends in a citation superscript (ref. 3, Vaswani et
al.). Plain-text extraction that drops superscript formatting renders it as
"0·13". The value is 0.1.

## 2. Optimisation

| Parameter | Value used | Code default | Where set | Applies to |
|---|---|---|---|---|
| Optimiser | AdamW | AdamW | `train.py` | all |
| Learning rate | 1e-4 | 1e-4 | `--lr` | all |
| Weight decay | 0.001 | 0.001 | `train.py` (hard-coded) | all |
| Batch size | 256 | 256 | `--batch_size` | all |
| Epochs | 20, fixed (early stopping disabled) | 150, with early stopping | `--epochs 20 --fixed_epochs 20` | all |
| Learning-rate schedule | linear decay after warm-up over the first 10% of steps | 10% | `train.py` | all |
| Mixed precision | enabled on CUDA | enabled | `train.py` | all |
| Gradient clipping | 1.0 | 1.0 | `train.py` (hard-coded) | all |
| Class weights | inverse of the S/R label frequencies in the training split, renormalised to mean 1 | computed | `main.py` | all |
| Random seed | 42 | 42 | `config.py` `SEED` | all |

## 3. Loss

| Parameter | Value used | Code default | Where set | Applies to |
|---|---|---|---|---|
| Classification loss | focal-modulated binary cross-entropy, γ = 1.0 | γ = 1.0 | `--focal_gamma` | all |
| MIC auxiliary loss weight | 0.1 | 0.05 | `--mic_aux_weight 0.1` | all |
| Lineage auxiliary loss | disabled (weight 0) | enabled at 0.05 | `--disable_lineage_aux` | all |
| Gene-disruption auxiliary loss | disabled (weight 0) | enabled at 0.05 | `--disable_disruption_aux` | all |
| Contrastive (SupCon) loss | not used (weight 0) | 0.0 | `--contrastive_weight` left at default | all |

Intermediate-phenotype (I) samples are excluded from the classification loss and
contribute only to the MIC auxiliary term when an MIC value is available.

## 4. Data and splits

| Parameter | Value used | Applies to |
|---|---|---|
| Dataset tag | `final` | all |
| Input | `data/final_processed_input_rebuilt/samples` (26,007 per-strain JSON files) | all |
| Development labels | `data/final_result.csv` (24,906 strains; PRJEB2138 excluded) | all |
| External labels | `data/final_result_external_PRJEB2138.csv` (841 strains) | external evaluation |
| Gene–drug map | `data/drug_genegrid_ext_completed.csv` | all |
| MIC table | `data/MIC.csv` | training (auxiliary head) |
| Lineage column | `L_result` of the label CSV | training |
| Full-training split | `data/splits/{drug}_final_fulltrain_all.json` (train = val = test = all labelled strains) | full-training models |
| Five-fold split | `data/splits/{drug}_final_fold{1..5}of5.json` | cross-validation |
| Allele-frequency filter | not applied | `fullaf`, `fullaf_5fold` |
| Allele-frequency filter | drop non-wild-type events with AF < 0.75, and events with missing AF | `afge75_fulltrain`, `afge75_5fold` (`--mutation_af_min 0.75 --mutation_af_filter_missing drop`) |

## 5. Experiments

| Experiment | Drugs | What it produces |
|---|---|---|
| `fullaf` | 18 (AMK, BDQ, CFZ, CPM, DLM, EMB, ETO, INH, KAN, LFX, LZD, MFX, OFX, PAS, PTO, PZA, RIF, SM) | the released model; external evaluation reported for the 10 drugs with PRJEB2138 phenotypes |
| `afge75_fulltrain` | the 10 drugs with external phenotypes | AF ≥ 75% input variant, full training |
| `fullaf_5fold`, `afge75_5fold` | all 18 | five-fold cross-validation on the development cohort |

## 6. Switches present in the code but not used for the reported results

These remain in the code so that the command line matches the version that was
run, but none of them is set in any reported experiment. Leaving them at their
defaults reproduces the paper.

| Switch | Default | Effect if enabled |
|---|---|---|
| `--contrastive_weight` | 0.0 | adds a supervised-contrastive term to the loss |
| `--contrastive_temperature` | 0.07 | temperature of that term; inert while the weight is 0 |
| `--phase2_epochs` | 0 | a second training stage; the whole stage is skipped at 0 |
| `--phase2_contrastive_weight`, `--phase2_use_sampler`, `--phase2_r_ratio` | 0.2 / on / 0.3 | only consulted when `--phase2_epochs` > 0 |
| `--aug`, `--aug_max_pairs` | off / 500 | recombination augmentation of the training set |
| `--aug_save_dir`, `--skip_augment` | empty / off | control a WHO-catalogue augmentation path that this recipe never enters |
| `--n_samples` | all | truncates the dataset; intended for smoke tests only |
| `--eval_weights` | unset | loads an existing checkpoint and evaluates it without training |
| `--lr_method` | `linear` | the only implemented schedule |
| `--run_gene_interactions`, `--max_interaction_genes_per_strain` | off / 12 | second-order gene ablation in `analyze.py`; not used for any reported figure |

#!/usr/bin/env python3
"""TBGF CLI entry point for model training."""
import time, ast, re, math, json, glob, importlib.util, os, sys
import numpy as np
from typing import List, Dict, Any, Tuple, Optional, Set
from pathlib import Path
from collections import defaultdict
import torch
from torch.utils.data import DataLoader
from datetime import datetime
import pandas as pd
from tqdm import tqdm
from sklearn.model_selection import train_test_split
from sklearn.metrics import (accuracy_score, precision_score, recall_score,
                              f1_score, roc_auc_score, confusion_matrix)
import matplotlib.pyplot as plt
from torch.optim import AdamW
from transformers import get_linear_schedule_with_warmup
from torch.amp import autocast, GradScaler
import torch.nn.functional as F
import random
import argparse
import copy as _copy

# ── Module imports (code split out into sibling modules) ──
_PACKAGE_ROOT = Path(__file__).resolve().parents[2]
for _code_subdir in (_PACKAGE_ROOT / 'code' / 'tbmutformer', _PACKAGE_ROOT / 'code' / 'analysis'):
    if str(_code_subdir) not in sys.path:
        sys.path.insert(0, str(_code_subdir))

from config import (
    set_global_seed, SEED, resolve_device, resolve_experiment_variant,
    build_experiment_paths, read_phenotype_csv,
    load_mic_data, EVENT_TOKEN_VOCAB, _EVENT_TYPE_TO_TOKEN_ID,
    ALL_EVENT_TOKEN_IDS, _parse_mic_value,
)
from data import (
    load_processed_feature_vocabs, resolve_drug_abbreviations,
    load_genegrids_for_drug, _extract_strain_id_from_json_name,
    load_labels_and_analyze_structure, preprocess_gene_segments,
    split_stratified,
)
from model import GeneSegmentDrugResistanceModel, GeneSegmentDataset, collate_fn
from train import train_model, evaluate_model
from losses import _bootstrap_ci_for_metrics


data_dir = str(_PACKAGE_ROOT / 'data' / 'final_processed_input_rebuilt' / 'samples')

drug_genegrid_file = str(_PACKAGE_ROOT / 'data' / 'drug_genegrid_ext_completed.csv')

LOF_EVENT_TYPE_TO_ID: Dict[str, int] = {
    'nonsense': 1,
    'stop_gained': 1,
    'frameshift': 2,
    'start_lost': 3,
    'stop_lost': 4,
}

LOF_PRIORITY: Tuple[int, ...] = (1, 2, 3, 4)

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Train Gene Drug Resistance Model")
    parser.add_argument('--drug', type=str, default='INH',
                        help='Drug abbreviation; accepts a column name from result.csv or a standard abbreviation from drug_genegrid.csv')
    parser.add_argument('--n_samples', type=int, default=None, help='Number of samples to use (default: all)')
    parser.add_argument('--num_cpus', type=int, default=None, help='Number of CPU cores for parallel data processing (default: chosen automatically for the device)')
    parser.add_argument('--dataset', type=str, choices=['sz', 'final'], default='final', help='Read samples from {dataset}_processed_input JSON; currently supports sz/final')
    parser.add_argument('--aa_init', type=str, choices=['random', 'physical', 'esm2'], default='esm2',
                        help='AA embedding initialisation: random=random, physical=physicochemical properties, esm2=linear projection of ESM-2 pretrained embeddings')
    parser.add_argument('--esm2_path', type=str,
                        default=str(_PACKAGE_ROOT / 'models' / 'esm2_t33_650M_UR50D'),
                        help='Local ESM-2 directory used with --aa_init esm2.')
    parser.add_argument('--use_gpu', type=int, nargs='?', const=0, default=0,
                        help='GPU index to use (>=0). Pass a negative value to force CPU.')
    parser.add_argument('--epochs', type=int, default=150, help='Number of epochs for main training (default 150)')
    parser.add_argument('--batch_size', type=int, default=256, help='Batch size for training and evaluation (default 256)')
    parser.add_argument('--gene_pool_heads', type=int, default=8, help='Number of heads in mutation-level multi-head attention pooling (default 8)')
    parser.add_argument('--sparse_gene_max_tokens', type=int, default=512,
                        help='Maximum number of sparse tokens kept per gene, including CLS/EOS (default 512)')
    parser.add_argument('--exp_root', type=str, default=str(_PACKAGE_ROOT / 'models'),
                        help='Root directory for experiment outputs (default <package root>/models)')
    parser.add_argument('--data_root', type=str, default=str(_PACKAGE_ROOT / 'data'),
                        help='Data root directory (default <package root>/data)')
    parser.add_argument(
        '--label_file',
        type=str,
        default='',
        help='Explicit path to the phenotype label CSV; when given, it takes precedence over the default resolved from --dataset.',
    )
    parser.add_argument('--lr', type=float, default=1e-4, help='Training learning rate' )
    parser.add_argument('--lr_method', type=str, default='linear', choices=['linear'],
                        help='Learning-rate schedule: warmup+linear (default)')
    parser.add_argument(
        '--focal_gamma',
        type=float,
        default=1.0,
        help='Focal loss gamma (0 = standard BCE; 2.0 recommended for severe class imbalance)',
    )
    parser.add_argument(
        '--output_suffix',
        type=str,
        default='',
        help='Output file suffix used to distinguish CV folds, e.g. _fold1of5',
    )
    parser.add_argument(
        '--split_ids_file',
        type=str,
        default='',
        help='External split file (JSON: {train:[sid,...], val:[sid,...], test:[sid,...]}). When given, the internal random split is skipped.',
    )
    parser.add_argument(
        '--fixed_epochs',
        type=int,
        default=0,
        help='Fixed number of training epochs (>0 disables early stopping; used for final CV retraining)',
    )
    parser.add_argument(
        '--mic_aux_weight',
        type=float,
        default=0.05,
        help='Weight of the auxiliary MIC regression loss (default 0.05). Larger values increase the share of the MIC head in the total loss.',
    )
    parser.add_argument(
        '--disable_lineage_aux',
        action='store_true',
        default=False,
        help='Disable the auxiliary lineage prediction task; its loss is not computed and the main resistance classification task is unaffected.',
    )
    parser.add_argument(
        '--disable_disruption_aux',
        action='store_true',
        default=False,
        help='Disable the auxiliary gene disruption prediction task; its loss is not computed and the main resistance classification task is unaffected.',
    )
    parser.add_argument(
        '--skip_internal_post_eval',
        action='store_true',
        default=False,
        help='Skip the repeated internal train/val/test evaluation after the model is saved; used for direct external validation after retraining on all samples.',
    )
    parser.add_argument(
        '--eval_weights',
        type=str,
        default=None,
        help='Offline re-evaluation path: given a trained .pth weight file, skip the training loop, load the weights and '
             'run the internal train/val/test evaluation and metrics CSV writing for the current split_ids (the same code path as in training). '
             'Used to recover metrics for 5-fold runs trained with --skip_internal_post_eval, without retraining.',
    )
    parser.add_argument(
        '--mutation_af_min',
        type=float,
        default=None,
        help='Drop non-WT mutation events with AF below this threshold at the loader level; no filtering if unset. Example: 0.75.',
    )
    parser.add_argument(
        '--mutation_af_filter_missing',
        choices=['drop', 'keep'],
        default='drop',
        help='With --mutation_af_min, how to handle non-WT mutation events that lack AF: drop=discard, keep=retain.',
    )
    args = parser.parse_args()

    set_global_seed(SEED)

    training_learning_rate = args.lr
    training_epochs = args.epochs
    training_batch_size = args.batch_size
    num_gene_pool_heads = args.gene_pool_heads
    lr_method = (args.lr_method or '').strip().lower()
    output_suffix = args.output_suffix if args.output_suffix else ''

    if training_batch_size <= 0:
        raise ValueError(f'--batch_size must be a positive integer; got {training_batch_size}')
    if num_gene_pool_heads <= 0:
        raise ValueError(f'--gene_pool_heads must be a positive integer; got {num_gene_pool_heads}')
    if args.sparse_gene_max_tokens <= 3:
        raise ValueError(f'--sparse_gene_max_tokens must be greater than 3; got {args.sparse_gene_max_tokens}')
    mutation_af_min = args.mutation_af_min
    if mutation_af_min is not None:
        mutation_af_min = float(mutation_af_min)
        if not (0.0 <= mutation_af_min <= 1.0):
            raise ValueError(f'--mutation_af_min must be within [0, 1]; got {mutation_af_min}')
    mutation_af_filter_enabled = mutation_af_min is not None
    mutation_af_filter_missing = str(args.mutation_af_filter_missing or 'drop').strip().lower()

    device = resolve_device(args.use_gpu)
    experiment_variant = resolve_experiment_variant()
    experiment_paths = build_experiment_paths(args.exp_root, experiment_variant)
    experiment_paths['root'].mkdir(parents=True, exist_ok=True)
    available_cpus = os.cpu_count() or 1
    if args.num_cpus is not None and args.num_cpus > 0:
        num_cpus = min(args.num_cpus, available_cpus)
    else:
        if torch.cuda.is_available():
            num_cpus = min(4, available_cpus)
        else:
            num_cpus = min(2, available_cpus)
    print(f"Using {num_cpus} CPU workers")

    print("Starting data processing...")

    def _resolve_label_files(dataset: str, explicit_label_file: str = '') -> List[str]:
        """Resolve the label file for processed_input."""
        if explicit_label_file:
            explicit_path = Path(explicit_label_file).expanduser()
            if not explicit_path.is_file():
                raise FileNotFoundError(f"label file not found: {explicit_path}")
            return [str(explicit_path)]
        root = Path(args.data_root)
        ds = (dataset or '').strip().lower()
        candidate = root / f'{ds}_result.csv'
        if not candidate.is_file():
            raise FileNotFoundError(f"label file not found: {candidate}")
        return [str(candidate)]

    def _resolve_data_dirs(dataset: str) -> List[str]:
        """Resolve the processed_input/samples JSON data source."""
        root = Path(args.data_root)
        ds = (dataset or '').strip().lower()
        if ds == 'sz':
            samples_dir = root / 'sz_processed_input' / 'samples'
            if not samples_dir.exists():
                raise FileNotFoundError(f"sz processed-input samples dir missing: {samples_dir}")
            return [str(samples_dir)]
        if ds == 'final':
            # Final model data source is the rebuilt processed-input dir only; no
            # silent fallback to the pre-rebuilt dir (that would silently use stale data).
            samples_dir = root / 'final_processed_input_rebuilt' / 'samples'
            if not samples_dir.exists():
                raise FileNotFoundError(
                    f"final processed-input samples dir missing: {samples_dir} "
                    "(final_processed_input_rebuilt is the only valid source)."
                )
            return [str(samples_dir)]
        raise ValueError(f"unsupported dataset for data-source resolution: {ds!r}")

    def _resolve_processed_root(dataset: str) -> Path:
        root = Path(args.data_root)
        ds = (dataset or '').strip().lower()
        if ds == 'final':
            processed = root / 'final_processed_input_rebuilt'
        else:
            processed = root / f'{ds}_processed_input'
        if not processed.exists():
            raise FileNotFoundError(f"processed-input root missing: {processed}")
        return processed

    data_dirs = _resolve_data_dirs(args.dataset)
    label_files = _resolve_label_files(args.dataset, args.label_file)

    if not label_files:
        requested_label_hint = args.label_file if args.label_file else f"{args.dataset}_result.csv"
        raise FileNotFoundError(
            f"Phenotype label file for dataset {args.dataset} not found; check that {requested_label_hint} exists."
        )
    if not data_dirs:
        raise FileNotFoundError(
            f"JSON sample directory for dataset {args.dataset} not found; check that {args.dataset}_processed_input/samples exists."
        )

    processed_root = _resolve_processed_root(args.dataset)
    feature_vocabs = load_processed_feature_vocabs(processed_root)

    phenotype_df = read_phenotype_csv(label_files[0])  # column names are taken from the first label file
    result_columns = [col for col in phenotype_df.columns if col != 'Run']
    result_column, canonical_abbr = resolve_drug_abbreviations(args.drug, result_columns)
    allowed_genegrids_list, gene_weights, gene_positions, gene_directions = load_genegrids_for_drug(canonical_abbr)
    gene_weights = {gene_name: 1.0 for gene_name in allowed_genegrids_list}
    allowed_genegrids = set(allowed_genegrids_list)
    use_flat_sequence_mode = True
    template_position_file = str(processed_root)
    template_positions_by_gene: Dict[str, List[int]] = {}
    analysis_metadata = {
        'drug': canonical_abbr,
        'drug_result_column': result_column,
        'allowed_genegrids': sorted(allowed_genegrids),
        'gene_weights': gene_weights,
        'gene_positions': gene_positions,
        'gene_directions': gene_directions,
        'template_position_file': template_position_file,
        'absolute_position_definition': 'aa_position_1based -> event_anchor_value -> genome_position -> site_index_1based',
        'input_representation': 'flat_mutation_token_sequence_with_component_embeddings' if use_flat_sequence_mode else 'event_token_sequence_with_component_embeddings',
        'token_embedding_formula': 'multi_level_token_type(LOF/NONSYN/SYN/NONCODING/OTHER) + component_embeddings',
        'token_segmentation': 'CLS + event_concat + EOS',
        'multi_level_event_tokens': {
            'EVENT_LOF': EVENT_TOKEN_VOCAB['EVENT_LOF'],
            'EVENT_NONSYN': EVENT_TOKEN_VOCAB['EVENT_NONSYN'],
            'EVENT_SYN': EVENT_TOKEN_VOCAB['EVENT_SYN'],
            'EVENT_NONCODING': EVENT_TOKEN_VOCAB['EVENT_NONCODING'],
            'EVENT_OTHER': EVENT_TOKEN_VOCAB['EVENT_OTHER'],
        },
        'event_type_to_token_id_mapping': {et: tid for et, tid in _EVENT_TYPE_TO_TOKEN_ID.items()},
        'use_flat_sequence_mode': bool(use_flat_sequence_mode),
        'mutation_af_filter': {
            'enabled': bool(mutation_af_filter_enabled),
            'min_af': float(mutation_af_min) if mutation_af_filter_enabled else None,
            'scope': 'non_wt_mutation_events_before_tokenization',
            'missing_policy': mutation_af_filter_missing,
            'comparison_role': 'data_loader_filter',
        },
        'gene_tag_embedding': 'enabled',
        'gene_pool_strategy': 'multi_head_mutation_attention_with_gene_level_aggregation',
        'num_gene_pool_heads': num_gene_pool_heads,
        'experiment_root': str(experiment_paths['root']),
        'experiment_variant': experiment_variant,
        'contrastive_weight': 0.0,
        'contrastive_temperature': 0.07,
        'loss_type': 'bce',
        'dataset': args.dataset,
        'lr_method': 'linear',
        'processed_input_root': str(processed_root),
        'label_file': str(label_files[0]),
    }
    print(f"Current drug: {canonical_abbr} (result column: {result_column})")
    print(f"Label file: {label_files[0]}")
    print(f"Linked GeneGrid count: {len(allowed_genegrids)}")
    print(f"Dataset: {args.dataset}")
    print(f"Experiment output directory: {experiment_paths['root']}")

    labels = {}
    genes: List[Dict[str, Any]] = []
    sample_files: List[str] = []
    lineage_map: Dict[str, Any] = {}
    patric_map: Dict[str, bool] = {}
    all_strains_data: List[Dict[str, Any]] = []

    labels, genes, sample_files, lineage_map, patric_map = load_labels_and_analyze_structure(
        label_files, data_dirs, result_column, allowed_genegrids=allowed_genegrids, lineage_column='L_result',
        template_positions_by_gene=template_positions_by_gene,
        gene_coordinate_map=gene_positions,
    )
    # Load MIC data (Scheme C auxiliary multi-task)
    mic_csv_path = Path(args.data_root) / 'MIC.csv'
    if not mic_csv_path.exists():
        raise FileNotFoundError(f"MIC file missing: {mic_csv_path}")
    mic_lookup = load_mic_data(str(mic_csv_path))
    mic_sample_count = sum(
        1 for sid in sample_files
        if _extract_strain_id_from_json_name(sid) in mic_lookup
    )
    print(f"MIC data: {len(mic_lookup)} strains loaded, with {mic_sample_count}/{len(sample_files)} overlapping training samples")
    
    all_strains_data = preprocess_gene_segments(
        data_dirs[0],
        sample_files,
        labels,
        genes,
        feature_vocabs,
        allowed_genegrids=allowed_genegrids,
        gene_weights=gene_weights,
        lineage_map=lineage_map,
        patric_map=patric_map,
        max_gene_length=args.sparse_gene_max_tokens,
        max_samples=args.n_samples,
        flatten_to_single_sequence=use_flat_sequence_mode,
        mic_lookup=mic_lookup,
        drug_abbr=canonical_abbr,
        gene_positions=gene_positions,
        mutation_af_min=mutation_af_min,
        mutation_af_filter_missing=mutation_af_filter_missing,
    )
    if all_strains_data:
        mic_available_count = sum(1 for d in all_strains_data if d.get('mic_available'))
        print(f"Valid MIC samples (high-quality + valid value): {mic_available_count}/{len(all_strains_data)} "
              f"({mic_available_count/len(all_strains_data)*100:.1f}%)")
    if args.n_samples is not None:
        all_strains_data = all_strains_data[:args.n_samples]

    if not all_strains_data:
        raise ValueError("No samples remain after filtering; please check drug-to-GeneGrid matching.")
    analysis_metadata['lineage_map'] = lineage_map
    # Reserve an explicit unknown lineage (0).
    lineage_to_idx = {val: idx for idx, val in enumerate([0, 1, 2, 3, 4])}
    num_lineages = len(lineage_to_idx)
    analysis_metadata['lineage_to_idx'] = lineage_to_idx
    feature_vocabs['gene_tag_vocab_size'] = int(len(genes) + 1)
    print(f"Loaded {len(genes)} genes: {[g['name'] for g in genes]}, {len(sample_files)} samples")
    print(f"Missing genes: {set(allowed_genegrids)-set(g['name'] for g in genes)}")
    
    for strain in all_strains_data:
        lineage_value = strain.get('lineage', 0)
        if lineage_value not in lineage_to_idx:
            lineage_value = 0
        strain['lineage'] = lineage_value
        strain['lineage_id'] = lineage_to_idx[lineage_value]

    analysis_metadata['num_lineages'] = num_lineages
    analysis_metadata['has_unknown_lineage'] = True
    analysis_metadata['unknown_lineage_idx'] = lineage_to_idx[0]
    
    print("Lineage summary:")
    print(f"  Recognized lineage values: {sorted(lineage_to_idx.keys())}")
    print(f"  Number of lineage classes: {num_lineages}")

    # Basic stats
    gene_lengths = [gene['length'] for gene in genes]
    print(f"Gene length summary: min={min(gene_lengths)}, max={max(gene_lengths)}, mean={np.mean(gene_lengths):.1f}")
    
    # Dataset split
    if args.split_ids_file and os.path.exists(args.split_ids_file):
        # External split mode
        with open(args.split_ids_file, 'r') as f:
            split_ids = json.load(f)
        sid_to_strain = {str(s['strain_id']): s for s in all_strains_data}
        train_data = [sid_to_strain[sid] for sid in split_ids.get('train', []) if sid in sid_to_strain]
        val_data   = [sid_to_strain[sid] for sid in split_ids.get('val', [])   if sid in sid_to_strain]
        test_data  = [sid_to_strain[sid] for sid in split_ids.get('test', [])  if sid in sid_to_strain]
        print(f"External split loaded: train={len(train_data)}, val={len(val_data)}, test={len(test_data)}")
    else:
        # Internal random split
        train_data, val_data, test_data = split_stratified(
            all_strains_data,
            train_ratio=0.6,
            val_ratio=0.2,
            test_ratio=0.2,
            seed=SEED,
        )

    total_n = len(all_strains_data)
    print(
        f"Split completed: train={len(train_data)} ({len(train_data)/max(1,total_n):.2%}), "
        f"val={len(val_data)} ({len(val_data)/max(1,total_n):.2%}), "
        f"test={len(test_data)} ({len(test_data)/max(1,total_n):.2%})"
    )


    split_rows = []
    for split_name, split_data in [('train', train_data), ('val', val_data), ('test', test_data)]:
        for item in split_data:
            raw_label = item.get('label', -1)
            try:
                label_int = int(float(raw_label))
            except (ValueError, TypeError):
                label_int = -1
            split_rows.append({
                'strain_id': item.get('strain_id'),
                'drug': canonical_abbr.upper(),
                'dataset': args.dataset,
                'split': split_name,
                'label': label_int,
                'lineage': int(item.get('lineage', 0)),
                'patric': bool(item.get('patric', False)),
            })
    split_df = pd.DataFrame(split_rows)
    split_dir = experiment_paths['split_records']
    split_dir.mkdir(parents=True, exist_ok=True)
    split_path = split_dir / f"{canonical_abbr.upper()}_{args.dataset}_split.csv"
    split_df.to_csv(split_path, index=False)
    print(f"Sample split record written to {split_path}")
    
    dataset_unknown_idx = lineage_to_idx[0]
    train_dataset = GeneSegmentDataset(train_data, unknown_lineage_idx=dataset_unknown_idx, use_flat_sequence=use_flat_sequence_mode)
    val_dataset = GeneSegmentDataset(val_data, unknown_lineage_idx=dataset_unknown_idx, use_flat_sequence=use_flat_sequence_mode)
    test_dataset = GeneSegmentDataset(test_data, unknown_lineage_idx=dataset_unknown_idx, use_flat_sequence=use_flat_sequence_mode)
    
    labels_list = [d['label'] for d in all_strains_data]
    unique, counts = np.unique(labels_list, return_counts=True)
    label_dist = dict(zip(unique.astype(int).tolist(), counts.astype(int).tolist()))
    print(f"Label distribution: {label_dist}")
    i_count = int(label_dist.get(2, 0))
    i_with_mic = sum(1 for d in all_strains_data if d.get('label') == 2 and d.get('mic_available'))
    if i_count > 0:
        print(f"  I-class (label=2): {i_count} strains, with {i_with_mic} valid MIC samples (used for MIC regression, excluded from binary classification)")
    
    # Class weights use training-set S/R labels only (I/CONFLICT excluded) so that validation/test label distributions are not used
    train_labels_list = [d['label'] for d in train_data]
    sr_labels = [l for l in train_labels_list if l in (0, 1)]
    if sr_labels:
        class_counts = np.bincount(sr_labels, minlength=2)
        class_weights = 1.0 / class_counts
        class_weights = class_weights / class_weights.sum() * len(class_weights)
        class_weights = torch.tensor(class_weights, dtype=torch.float)
    else:
        class_weights = torch.tensor([1.0, 1.0], dtype=torch.float)
    print(f"Class weights (S/R only): {class_weights}")

    model = GeneSegmentDrugResistanceModel(
        token_vocab_size=feature_vocabs['token_vocab_size'],
        aa_ref_vocab_size=feature_vocabs['aa_ref_vocab_size'],
        aa_alt_vocab_size=feature_vocabs['aa_alt_vocab_size'],
        event_type_vocab_size=feature_vocabs['event_type_vocab_size'],
        nt_signature_vocab_size=feature_vocabs['nt_signature_vocab_size'],
        aa_ref_pad_idx=feature_vocabs['aa_ref_pad_id'],
        aa_alt_pad_idx=feature_vocabs['aa_alt_pad_id'],
        event_type_pad_idx=feature_vocabs['event_type_pad_id'],
        nt_signature_pad_idx=feature_vocabs['nt_signature_pad_id'],
        gene_tag_vocab_size=int(feature_vocabs.get('gene_tag_vocab_size', len(genes) + 1)),
        dropout=0.1,
        num_lineages=num_lineages,
        num_gene_pool_heads=num_gene_pool_heads,
    )
    
    warmup_steps: Optional[int] = None
    print(
        f"Starting main training (epochs={training_epochs}, lr={training_learning_rate}, lr_method=linear, aa_init={args.aa_init})"
    )

    train_patience = 10

    # ── Fixed-epoch mode (for final CV retraining) ──
    _epochs = training_epochs
    if args.fixed_epochs > 0:
        _epochs = int(args.fixed_epochs)
        train_patience = 999
        print(f"[CV final] Fixed {_epochs} epochs; early stopping disabled")

    external_split_mode = bool(args.split_ids_file and os.path.exists(args.split_ids_file))

    if args.eval_weights:
        # ── Offline re-evaluation path: load saved weights, skip training, go straight to the evaluation/CSV writing below (line 740+) ──
        wpath = Path(args.eval_weights).expanduser().resolve()
        if not wpath.exists():
            raise SystemExit(f"[eval_weights] weight file not found: {wpath}")
        state = torch.load(str(wpath), map_location='cpu')
        missing, unexpected = model.load_state_dict(state, strict=False)
        if missing:
            print(f"[eval_weights] WARNING missing keys ({len(missing)}): {missing[:5]}")
        if unexpected:
            print(f"[eval_weights] WARNING unexpected keys ({len(unexpected)}): {unexpected[:5]}")
        model = model.to(device)
        print(f"[eval_weights] loaded weights from {wpath}; skipping training, running internal eval")
    else:
        model = train_model(
        train_dataset=train_dataset,
        val_dataset=val_dataset,
        feature_vocabs=feature_vocabs,
        learning_rate=training_learning_rate,
        batch_size=training_batch_size,
        epochs=_epochs,
        patience=train_patience,
        class_weights=class_weights,
        model=model,
        extra_metadata=analysis_metadata,
        num_lineages=num_lineages,
        device=device,
        warmup_steps=warmup_steps,
        lr_method=lr_method,
        output_suffix=output_suffix,
        num_gene_pool_heads=num_gene_pool_heads,
        contrastive_weight=0.0,
        contrastive_temperature=0.07,
        focal_gamma=float(args.focal_gamma),
        experiment_paths=experiment_paths,
        genes_metadata=genes,
        sample_files_metadata=sample_files,
        all_strains_data_metadata=all_strains_data,
        split_data={'train': train_data, 'val': val_data, 'test': test_data},
        gpu_id=args.use_gpu,
        num_workers=num_cpus,
        grad_accum_steps=1,
        use_flat_sequence_mode=use_flat_sequence_mode,
        return_training_info=False,
        aa_init=args.aa_init,
        esm2_path=args.esm2_path,
        mic_aux_weight=float(args.mic_aux_weight),
        lineage_aux_weight=0.0 if args.disable_lineage_aux else 0.05,
        disruption_aux_weight=0.0 if args.disable_disruption_aux else 0.05,
        data_loader_config={
            'dataset': str(args.dataset),
            'data_root': str(Path(args.data_root).expanduser().resolve()),
            'processed_input_root': str(processed_root),
            'sparse_gene_max_tokens': int(args.sparse_gene_max_tokens),
            'use_flat_sequence_mode': bool(use_flat_sequence_mode),
            'mutation_af_filter': dict(analysis_metadata.get('mutation_af_filter', {})),
        },
        suppress_validation_metrics_in_logs=external_split_mode,
    )

    if args.skip_internal_post_eval:
        print("Internal post-training evaluation skipped; model is ready for external validation.")
        raise SystemExit(0)

    # Final evaluation on train/val/test
    train_loader_eval = DataLoader(train_dataset, batch_size=training_batch_size, collate_fn=collate_fn)
    val_loader_eval = DataLoader(val_dataset, batch_size=training_batch_size, collate_fn=collate_fn)
    test_loader = DataLoader(test_dataset, batch_size=training_batch_size, collate_fn=collate_fn)
    train_metrics, train_raw = evaluate_model(model, train_loader_eval, device, class_weights=class_weights, return_raw=True, focal_gamma=float(args.focal_gamma))
    val_metrics, val_raw = evaluate_model(model, val_loader_eval, device, class_weights=class_weights, return_raw=True, focal_gamma=float(args.focal_gamma))
    test_metrics, test_raw = evaluate_model(model, test_loader, device, class_weights=class_weights, return_raw=True, focal_gamma=float(args.focal_gamma))

    ci_bootstrap_rounds = int(os.environ.get('DR_CI_BOOTSTRAP', '300'))
    ci_alpha = float(os.environ.get('DR_CI_ALPHA', '0.95'))
    train_ci = _bootstrap_ci_for_metrics(train_raw['y_true'], train_raw['y_prob'], train_raw['sample_losses'], n_bootstrap=ci_bootstrap_rounds, alpha=ci_alpha, seed=SEED)
    val_ci = _bootstrap_ci_for_metrics(val_raw['y_true'], val_raw['y_prob'], val_raw['sample_losses'], n_bootstrap=ci_bootstrap_rounds, alpha=ci_alpha, seed=SEED + 1)
    test_ci = _bootstrap_ci_for_metrics(test_raw['y_true'], test_raw['y_prob'], test_raw['sample_losses'], n_bootstrap=ci_bootstrap_rounds, alpha=ci_alpha, seed=SEED + 2)
    print("Train split metrics:")
    for k, v in train_metrics.items():
        if k == 'auc' or k.startswith('aug_'):
            continue
        print(f"  {k}: {v:.4f}")
    print("Validation split metrics:")
    for k, v in val_metrics.items():
        if k == 'auc' or k.startswith('aug_'):
            continue
        print(f"  {k}: {v:.4f}")
    print("Test split metrics:")
    for k, v in test_metrics.items():
        if k == 'auc' or k.startswith('aug_'):
            continue
        print(f"  {k}: {v:.4f}")
    # Augmented-sample metrics (printed for validation only; the test set should contain no augmented samples)
    if val_metrics.get('aug_n', 0) > 0:
        print(f"  Augmented samples (validation): Acc={val_metrics.get('aug_acc', float('nan')):.4f} (n={val_metrics['aug_n']})")
    if train_metrics.get('aug_n', 0) > 0:
        print(f"  Augmented samples (train): Acc={train_metrics.get('aug_acc', float('nan')):.4f} (n={train_metrics['aug_n']})")

    metrics_dir = experiment_paths['metrics']
    metrics_dir.mkdir(parents=True, exist_ok=True)
    metrics_filename = f"{canonical_abbr.upper()}.csv"
    metrics_path = metrics_dir / metrics_filename

    def _metrics_row(
        split_name: str,
        m: Dict[str, float],
        ci: Dict[str, Tuple[float, float]],
    ) -> Dict[str, Any]:
        def _ci_low(metric_key: str) -> float:
            return round(float(ci.get(metric_key, (float('nan'), float('nan')))[0]), 6)

        def _ci_high(metric_key: str) -> float:
            return round(float(ci.get(metric_key, (float('nan'), float('nan')))[1]), 6)

        return {
            'timestamp': datetime.now().isoformat(timespec='seconds'),
            'drug': canonical_abbr.upper(),
            'dataset': args.dataset,
            'split': split_name,
            'loss': round(float(m.get('loss', 0.0)), 6),
            'loss_ci_low': _ci_low('loss'),
            'loss_ci_high': _ci_high('loss'),
            'acc': round(float(m.get('acc', m.get('accuracy', 0.0))), 6),
            'acc_ci_low': _ci_low('acc'),
            'acc_ci_high': _ci_high('acc'),
            'pre': round(float(m.get('pre', m.get('precision', 0.0))), 6),
            'pre_ci_low': _ci_low('pre'),
            'pre_ci_high': _ci_high('pre'),
            'rec': round(float(m.get('rec', m.get('recall', 0.0))), 6),
            'rec_ci_low': _ci_low('rec'),
            'rec_ci_high': _ci_high('rec'),
            'f1': round(float(m.get('f1', 0.0)), 6),
            'f1_ci_low': _ci_low('f1'),
            'f1_ci_high': _ci_high('f1'),
            'spe': round(float(m.get('spe', 0.0)), 6),
            'spe_ci_low': _ci_low('spe'),
            'spe_ci_high': _ci_high('spe'),
            'npv': round(float(m.get('npv', 0.0)), 6),
            'npv_ci_low': _ci_low('npv'),
            'npv_ci_high': _ci_high('npv'),
            'auroc': round(float(m.get('auroc', m.get('auc', 0.0))), 6),
            'auroc_ci_low': _ci_low('auroc'),
            'auroc_ci_high': _ci_high('auroc'),
        }

    metrics_rows = [
        _metrics_row('train', train_metrics, train_ci),
        _metrics_row('val', val_metrics, val_ci),
    ]
    # Within-fold evaluation has test=val (internal split); skip the test row to avoid a duplicate
    if not output_suffix or '_fold' not in output_suffix:
        metrics_rows.append(_metrics_row('test', test_metrics, test_ci))
    desired_metric_columns = [
        'timestamp', 'drug', 'dataset', 'split',
        'loss', 'loss_ci_low', 'loss_ci_high',
        'acc', 'acc_ci_low', 'acc_ci_high',
        'pre', 'pre_ci_low', 'pre_ci_high',
        'rec', 'rec_ci_low', 'rec_ci_high',
        'f1', 'f1_ci_low', 'f1_ci_high',
        'spe', 'spe_ci_low', 'spe_ci_high',
        'npv', 'npv_ci_low', 'npv_ci_high',
        'auroc', 'auroc_ci_low', 'auroc_ci_high',
    ]
    metrics_df = pd.DataFrame(metrics_rows).reindex(columns=desired_metric_columns)
    if metrics_path.exists():
        existing_df = pd.read_csv(metrics_path)
        existing_df = existing_df.reindex(columns=desired_metric_columns)
        metrics_df = pd.concat([existing_df, metrics_df], axis=0, ignore_index=True)
    metrics_df.to_csv(metrics_path, index=False)
    print(f"Train/validation/test metrics (one row per split) written to {metrics_path}")

    print("Training completed!")

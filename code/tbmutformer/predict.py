#!/usr/bin/env python3
"""Inference entrypoint using scripts/model.py + scripts/data.py modules.

Key behavior:
1) Require --experiment_dir to load a complete trained experiment.
2) Load model weights + model_config.json from experiment directory.
3) Predict on selected split for final/sz rebuilt datasets.
4) For sz dataset, force full-sample prediction (ignore split filter).
5) Save outputs under {experiment_dir}/{final|sz}_predict/.
"""

import argparse
import json
import os
import sys
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader

_PACKAGE_ROOT = Path(__file__).resolve().parents[2]
for _code_subdir in (_PACKAGE_ROOT / 'code' / 'tbmutformer', _PACKAGE_ROOT / 'code' / 'analysis'):
    if str(_code_subdir) not in sys.path:
        sys.path.insert(0, str(_code_subdir))

from config import resolve_device, slugify
from data import (
    load_genegrids_for_drug,
    load_labels_and_analyze_structure,
    load_processed_feature_vocabs,
    preprocess_gene_segments,
    resolve_drug_abbreviations,
)
from model import GeneSegmentDataset, GeneSegmentDrugResistanceModel, collate_fn
from train import evaluate_model
from losses import _bootstrap_ci_for_metrics, _compute_binary_metrics_from_arrays

DATASET_TAGS: Tuple[str, ...] = ('final', 'sz')


def _resolve_processed_root(data_root: Path, dataset: str) -> Path:
    ds = (dataset or '').strip().lower()
    candidate = data_root / f'{ds}_processed_input_rebuilt'
    for required in (candidate / 'feature_vocabs.json', candidate / 'samples'):
        if not required.exists():
            raise FileNotFoundError(f'Expected processed data path not found: {required}')
    return candidate


def _resolve_paths(args: argparse.Namespace) -> Tuple[List[str], List[str]]:
    if args.label_files and args.data_dirs:
        if len(args.label_files) != len(args.data_dirs):
            raise ValueError("--label_files and --data_dirs must have the same length")
        return args.label_files, args.data_dirs
    data_root = Path(args.data_root).expanduser().resolve()
    if args.dataset == 'final':
        label_file = data_root / 'final_result.csv'
        processed_root = _resolve_processed_root(data_root, 'final')
        return [str(label_file)], [str(processed_root / 'samples')]
    if args.dataset == 'sz':
        label_file = data_root / 'sz_result.csv'
        processed_root = _resolve_processed_root(data_root, 'sz')
        return [str(label_file)], [str(processed_root / 'samples')]
    raise ValueError(f"Unsupported dataset: {args.dataset}")


def _load_model_config(experiment_dir: Path) -> Optional[Dict[str, Any]]:
    cfg_path = experiment_dir / 'model_config.json'
    if not cfg_path.is_file():
        return None
    try:
        with open(cfg_path, 'r', encoding='utf-8') as f:
            return json.load(f)
    except Exception:
        return None


def _find_model_path(experiment_dir: Path, canonical_abbr: str, dataset: str, explicit_model_path: Optional[str]) -> Path:
    if explicit_model_path:
        p = Path(explicit_model_path).expanduser().resolve()
        if not p.is_file():
            raise FileNotFoundError(f'Model file does not exist: {p}')
        return p

    model_dir = experiment_dir / 'model_weights'
    if not model_dir.is_dir():
        raise FileNotFoundError(f'Model directory not found: {model_dir}')

    patterns = [
        f'{canonical_abbr}_{dataset}_*.pth',
        f'{canonical_abbr}_*.pth',
    ]
    candidates: List[Path] = []
    for pattern in patterns:
        candidates.extend(sorted(model_dir.glob(pattern)))
    candidates = [p for p in candidates if '_fold' not in p.stem]
    if not candidates:
        raise FileNotFoundError(f'No model file for drug {canonical_abbr} was found in {model_dir}')
    uniq = sorted(set(candidates))
    if len(uniq) > 1:
        raise ValueError(
            f'ambiguous model files for {canonical_abbr}: {len(uniq)} candidates '
            f'({[str(p) for p in uniq]}). No silent latest-checkpoint pick — pass --model_path explicitly.'
        )
    return uniq[0]


def _resolve_prediction_drug(drug_key: str, available_result_cols: List[str]) -> Tuple[str, str]:
    return resolve_drug_abbreviations(drug_key, available_result_cols)


def _list_predictable_drugs(label_files: List[str]) -> List[Tuple[str, str]]:
    if not label_files:
        return []
    df = pd.read_csv(label_files[0])
    exclude = {'Run', 'L_result', 'source', 'patric'}
    candidates: List[Tuple[str, str]] = []
    for col in df.columns:
        if col in exclude:
            continue
        vals = set(df[col].dropna().astype(str).str.strip().str.upper().tolist())
        if not vals.intersection({'S', 'R'}):
            continue
        try:
            result_col, canonical_abbr = _resolve_prediction_drug(col, df.columns.tolist())
        except Exception:
            continue
        candidates.append((result_col, canonical_abbr))
    seen = set()
    ordered: List[Tuple[str, str]] = []
    for result_col, canonical_abbr in candidates:
        key = (result_col, canonical_abbr)
        if key in seen:
            continue
        seen.add(key)
        ordered.append(key)
    return ordered


def _load_split_map(experiment_dir: Path, drug: str, dataset: str) -> Dict[str, str]:
    split_file = experiment_dir / 'split_records' / f'{drug}_{dataset}_split.csv'
    if not split_file.is_file():
        return {}
    df = pd.read_csv(split_file)
    if 'strain_id' not in df.columns or 'split' not in df.columns:
        return {}
    return {
        str(row['strain_id']): str(row['split']).strip().lower()
        for _, row in df[['strain_id', 'split']].dropna().iterrows()
    }


def _filter_strains_by_split(
    strains: List[Dict[str, Any]],
    split_map: Dict[str, str],
    split_name: str,
) -> List[Dict[str, Any]]:
    target = str(split_name or 'all').strip().lower()
    if target in {'all', ''}:
        return strains
    if not split_map:
        return strains
    return [
        s for s in strains
        if str(split_map.get(str(s.get('strain_id', '')), '')).strip().lower() == target
    ]


def _build_model(
    feature_vocabs: Dict[str, Any],
    num_lineages: int,
    device: torch.device,
    *,
    model_path: Path,
    model_config: Optional[Dict[str, Any]] = None,
) -> GeneSegmentDrugResistanceModel:
    checkpoint = torch.load(str(model_path), map_location='cpu')

    def _ckpt_rows(key: str) -> Optional[int]:
        tensor = checkpoint.get(key)
        if isinstance(tensor, torch.Tensor) and tensor.ndim >= 1:
            return int(tensor.shape[0])
        return None

    # Read architecture parameters from model_config.json when available
    config = model_config

    if config is not None:
        print('[config] Loading model architecture from experiment_dir/model_config.json')
        hidden_size = int(config['hidden_size'])
        token_vocab_size = int(config['token_vocab_size'])
        aa_ref_vocab_size = int(config['aa_ref_vocab_size'])
        aa_alt_vocab_size = int(config['aa_alt_vocab_size'])
        event_type_vocab_size = int(config['event_type_vocab_size'])
        nt_signature_vocab_size = int(config['nt_signature_vocab_size'])
        gene_tag_vocab_size = int(config['gene_tag_vocab_size'])
        num_gene_pool_heads = int(config['num_gene_pool_heads'])
        legacy_component_fusion = bool(config['legacy_component_fusion'])
        dropout = float(config.get('dropout', 0.0))
        aa_ref_pad_idx = int(config.get('aa_ref_pad_idx', 0))
        aa_alt_pad_idx = int(config.get('aa_alt_pad_idx', 0))
        event_type_pad_idx = int(config.get('event_type_pad_idx', 0))
        nt_signature_pad_idx = int(config.get('nt_signature_pad_idx', 0))
        ge = config.get('gene_encoder', {}) or {}
        gene_encoder_num_layers = int(ge.get('num_layers', 4))
        gene_encoder_num_heads = int(ge.get('num_heads', 8))
        rbf = config.get('rbf_position_encoder', {}) or {}
        rbf_num_anchors = int(rbf.get('num_anchors', 512))
        rbf_sigma = float(rbf.get('sigma', 25.0))
        film_cfg = config.get('film', {}) or {}
        lineage_embed_dim = int(film_cfg.get('lineage_embed_dim', 32))
        # num_lineages follows the checkpoint tensor shape and overrides the JSON value to avoid a mismatch
        num_lineages_ckpt = int(config.get('num_lineages', num_lineages))
        if 'simple_lineage_head.weight' in checkpoint:
            ckpt_lin = int(checkpoint['simple_lineage_head.weight'].shape[0])
            if ckpt_lin != num_lineages_ckpt:
                print(f'[config] JSON num_lineages={config.get("num_lineages")}, checkpoint={ckpt_lin}; using checkpoint value')
                num_lineages_ckpt = ckpt_lin

        # If the JSON and the checkpoint disagree, the checkpoint dimensions take precedence
        token_vocab_size = _ckpt_rows('gene_encoder.embeddings.weight') or token_vocab_size
        aa_ref_vocab_size = _ckpt_rows('aa_ref_embedding.weight') or aa_ref_vocab_size
        aa_alt_vocab_size = _ckpt_rows('aa_alt_embedding.weight') or aa_alt_vocab_size
        event_type_vocab_size = _ckpt_rows('event_type_embedding.weight') or event_type_vocab_size
        nt_signature_vocab_size = _ckpt_rows('nt_signature_embedding.weight') or nt_signature_vocab_size
        gene_tag_vocab_size = _ckpt_rows('gene_tag_embedding.weight') or gene_tag_vocab_size

        if _ckpt_rows('gene_tag_embedding.weight') and _ckpt_rows('gene_tag_embedding.weight') != int(config['gene_tag_vocab_size']):
            print(
                f"[config] gene_tag_vocab_size JSON={config['gene_tag_vocab_size']} "
                f"!= checkpoint={_ckpt_rows('gene_tag_embedding.weight')}; using checkpoint value"
            )
        if _ckpt_rows('gene_pool_queries') and _ckpt_rows('gene_pool_queries') != num_gene_pool_heads:
            print(
                f"[config] num_gene_pool_heads JSON={num_gene_pool_heads} "
                f"!= checkpoint={_ckpt_rows('gene_pool_queries')}; using checkpoint value"
            )
            num_gene_pool_heads = int(_ckpt_rows('gene_pool_queries'))
    else:
        # Fallback: infer all vocab sizes and architecture parameters from the checkpoint
        print('[info] model_config.json not found; inferring architecture from checkpoint')
        legacy_component_fusion = not any(str(key).startswith('content_fuse.') for key in checkpoint.keys())
        hidden_size = int(checkpoint['gene_encoder.embeddings.weight'].shape[1])
        token_vocab_size = int(checkpoint['gene_encoder.embeddings.weight'].shape[0])
        aa_ref_vocab_size = int(checkpoint['aa_ref_embedding.weight'].shape[0])
        aa_alt_vocab_size = int(checkpoint['aa_alt_embedding.weight'].shape[0])
        event_type_vocab_size = int(checkpoint['event_type_embedding.weight'].shape[0])
        nt_signature_vocab_size = int(checkpoint['nt_signature_embedding.weight'].shape[0])
        gene_tag_vocab_size = int(checkpoint['gene_tag_embedding.weight'].shape[0])
        num_gene_pool_heads = int(checkpoint['gene_pool_queries'].shape[0])
        num_lineages_ckpt = int(checkpoint['simple_lineage_head.weight'].shape[0]) if 'simple_lineage_head.weight' in checkpoint else num_lineages
        dropout = 0.1
        aa_ref_pad_idx = feature_vocabs.get('aa_ref_pad_id', 0)
        aa_alt_pad_idx = feature_vocabs.get('aa_alt_pad_id', 0)
        event_type_pad_idx = feature_vocabs.get('event_type_pad_id', 0)
        nt_signature_pad_idx = feature_vocabs.get('nt_signature_pad_id', 0)
        encoder_layer_keys = [k for k in checkpoint.keys() if k.startswith('gene_encoder.encoder.layers.') and k.endswith('.norm1.weight')]
        gene_encoder_num_layers = len(encoder_layer_keys) if encoder_layer_keys else 4
        gene_encoder_num_heads = 8  # cannot be inferred reliably from the state_dict; use the default
        rbf_num_anchors = int(checkpoint['rbf_anchor_embeddings.weight'].shape[0]) if 'rbf_anchor_embeddings.weight' in checkpoint else 512
        rbf_sigma = 25.0
        lineage_embed_dim = int(checkpoint['lineage_embedding.weight'].shape[1]) if 'lineage_embedding.weight' in checkpoint else 32

    model = GeneSegmentDrugResistanceModel(
        token_vocab_size=token_vocab_size,
        aa_ref_vocab_size=aa_ref_vocab_size,
        aa_alt_vocab_size=aa_alt_vocab_size,
        event_type_vocab_size=event_type_vocab_size,
        nt_signature_vocab_size=nt_signature_vocab_size,
        aa_ref_pad_idx=aa_ref_pad_idx,
        aa_alt_pad_idx=aa_alt_pad_idx,
        event_type_pad_idx=event_type_pad_idx,
        nt_signature_pad_idx=nt_signature_pad_idx,
        gene_tag_vocab_size=gene_tag_vocab_size,
        dropout=dropout,
        num_lineages=num_lineages_ckpt,
        num_gene_pool_heads=num_gene_pool_heads,
        hidden_size=hidden_size,
        legacy_component_fusion=legacy_component_fusion,
        gene_encoder_num_layers=gene_encoder_num_layers,
        gene_encoder_num_heads=gene_encoder_num_heads,
        rbf_num_anchors=rbf_num_anchors,
        rbf_sigma=rbf_sigma,
        lineage_embed_dim=lineage_embed_dim,
    )

    missing_keys, unexpected_keys = model.load_state_dict(checkpoint, strict=False)
    if legacy_component_fusion:
        expected_missing_prefixes = ('content_fuse.', 'location_fuse.', 'component_fuse.')
        missing_keys = [key for key in missing_keys if not key.startswith(expected_missing_prefixes)]
        print('[compat] legacy checkpoint detected; using sum-fusion forward path')
    if missing_keys:
        print(f'[warn] Missing keys: {missing_keys}')
    if unexpected_keys:
        print(f'[warn] Unexpected keys: {unexpected_keys}')
    model.to(device)
    model.eval()
    return model


def build_strains_from_labels(
    *,
    label_files: Sequence[str],
    data_dirs: Sequence[str],
    processed_root: Path,
    result_column: str,
    canonical_abbr: str,
    model_config: Optional[Dict[str, Any]] = None,
    sparse_gene_max_tokens: int = 512,
    max_samples: Optional[int] = None,
    mutation_af_min: Optional[float] = None,
    mutation_af_filter_missing: Optional[str] = None,
) -> List[Dict[str, Any]]:
    """Build model-input strain dicts from explicit label files / sample dirs.

    Shared by `predict.py` (external performance eval) and the joint
    all-data interpretability payload builder, so external samples are
    tokenized identically to the frozen training model: same genegrid,
    same processed feature vocab, same flat-sequence mode, same AF filter.
    """
    genes_for_drug, _default_gene_weights, gene_positions, _ = load_genegrids_for_drug(canonical_abbr)
    allowed_genegrids = set(genes_for_drug)
    gene_weights = {gene_name: 1.0 for gene_name in genes_for_drug}

    feature_vocabs = load_processed_feature_vocabs(processed_root)

    dl_cfg = (model_config or {}).get('data_loader', {}) if isinstance(model_config, dict) else {}
    af_filter_cfg = dl_cfg.get('mutation_af_filter', {}) if isinstance(dl_cfg, dict) else {}
    resolved_mutation_af_min = mutation_af_min
    if resolved_mutation_af_min is None and bool(af_filter_cfg.get('enabled', False)):
        resolved_mutation_af_min = af_filter_cfg.get('min_af')
    if resolved_mutation_af_min is not None:
        resolved_mutation_af_min = float(resolved_mutation_af_min)
    resolved_mutation_af_filter_missing = mutation_af_filter_missing
    if resolved_mutation_af_filter_missing is None:
        resolved_mutation_af_filter_missing = str(af_filter_cfg.get('missing_policy', 'drop'))

    # Load strains using the training module's loader
    labels_part, genes_part, sample_files_part, lineage_map_part, patric_map_part = load_labels_and_analyze_structure(
        label_files,
        data_dirs,
        result_column,
        allowed_genegrids=allowed_genegrids,
        lineage_column='L_result',
    )
    strains = preprocess_gene_segments(
        data_dirs[0],
        sample_files_part,
        labels_part,
        genes_part,
        feature_vocabs,
        allowed_genegrids=allowed_genegrids,
        gene_weights=gene_weights,
        lineage_map=lineage_map_part,
        patric_map=patric_map_part,
        max_gene_length=int(sparse_gene_max_tokens),
        max_samples=int(max_samples) if max_samples is not None and int(max_samples) > 0 else None,
        flatten_to_single_sequence=True,
        gene_positions=gene_positions,
        mutation_af_min=resolved_mutation_af_min,
        mutation_af_filter_missing=resolved_mutation_af_filter_missing,
    )

    # Normalize lineage to the training lineage index (0..4, 0 = unknown).
    for strain in strains:
        lv = strain.get('lineage', 0)
        if lv not in {0, 1, 2, 3, 4}:
            lv = 0
        strain['lineage'] = lv
        strain['lineage_id'] = lv
    return strains


def _prepare_prediction_context(
    *,
    args: argparse.Namespace,
    result_column: str,
    canonical_abbr: str,
    model_path: Path,
) -> Tuple:
    device = resolve_device(args.use_gpu)
    label_files, data_dirs = _resolve_paths(args)

    experiment_dir = Path(args.experiment_dir).expanduser().resolve()
    model_config = _load_model_config(experiment_dir)

    processed_root = _resolve_processed_root(Path(args.data_root).expanduser().resolve(), args.dataset)
    strains = build_strains_from_labels(
        label_files=label_files,
        data_dirs=data_dirs,
        processed_root=processed_root,
        result_column=result_column,
        canonical_abbr=canonical_abbr,
        model_config=model_config,
        sparse_gene_max_tokens=int(getattr(args, 'sparse_gene_max_tokens', 512)),
        max_samples=int(args.max_samples) if args.max_samples is not None and int(args.max_samples) > 0 else None,
        mutation_af_min=args.mutation_af_min,
        mutation_af_filter_missing=args.mutation_af_filter_missing,
    )
    if not strains:
        raise ValueError(f'No inference samples found for drug {canonical_abbr}')

    # Split filter: the sz dataset is always predicted in full
    requested_split = str(args.eval_split or 'all').strip().lower()
    if str(args.dataset).strip().lower() == 'sz':
        if requested_split != 'all':
            print('[info] The sz dataset always uses all samples for prediction; ignoring --eval_split')
        requested_split = 'all'
    else:
        split_map = _load_split_map(experiment_dir, canonical_abbr, str(args.dataset).strip().lower())
        if requested_split != 'all' and split_map:
            before_n = len(strains)
            strains = _filter_strains_by_split(strains, split_map, requested_split)
            print(f'[info] Applied split filter: {requested_split}; keeping {len(strains)}/{before_n} samples')
            if not strains:
                raise ValueError(f'No samples remain after split={requested_split}; please check split_records')
        elif requested_split != 'all' and not split_map:
            print('[warn] split_records not found; falling back to all-sample prediction')
            requested_split = 'all'

    # Lineage
    num_lineages = 5
    for strain in strains:
        lv = strain.get('lineage', 0)
        if lv not in {0, 1, 2, 3, 4}:
            lv = 0
        strain['lineage'] = lv
        strain['lineage_id'] = lv

    dataset = GeneSegmentDataset(strains, use_flat_sequence=True)
    data_loader = DataLoader(dataset, batch_size=args.batch_size, collate_fn=collate_fn)

    feature_vocabs = load_processed_feature_vocabs(processed_root)
    model = _build_model(
        feature_vocabs=feature_vocabs,
        num_lineages=num_lineages,
        device=device,
        model_path=model_path,
        model_config=model_config,
    )

    # Resolve the AF filter metadata for provenance (mirrors the logic used
    # inside build_strains_from_labels, which already applied the filter).
    dl_cfg = (model_config or {}).get('data_loader', {}) if isinstance(model_config, dict) else {}
    af_filter_cfg = dl_cfg.get('mutation_af_filter', {}) if isinstance(dl_cfg, dict) else {}
    resolved_mutation_af_min = getattr(args, 'mutation_af_min', None)
    if resolved_mutation_af_min is None and bool(af_filter_cfg.get('enabled', False)):
        resolved_mutation_af_min = af_filter_cfg.get('min_af')
    if resolved_mutation_af_min is not None:
        resolved_mutation_af_min = float(resolved_mutation_af_min)
    resolved_mutation_af_filter_missing = getattr(args, 'mutation_af_filter_missing', None)
    if resolved_mutation_af_filter_missing is None:
        resolved_mutation_af_filter_missing = str(af_filter_cfg.get('missing_policy', 'drop'))

    return data_loader, model, strains, {
        'device': device,
        'model_path': str(model_path),
        'eval_split': requested_split,
        'label_files': label_files,
        'experiment_dir': str(experiment_dir),
        'mutation_af_filter': {
            'enabled': resolved_mutation_af_min is not None,
            'min_af': float(resolved_mutation_af_min) if resolved_mutation_af_min is not None else None,
            'missing_policy': str(resolved_mutation_af_filter_missing),
            'source': 'cli_or_model_config',
        },
    }


def _run_single_drug(
    *,
    args: argparse.Namespace,
    result_column: str,
    canonical_abbr: str,
    model_path: Path,
    timestamp: str,
) -> Dict[str, Any]:
    data_loader, model, _strains, extra = _prepare_prediction_context(
        args=args,
        result_column=result_column,
        canonical_abbr=canonical_abbr,
        model_path=model_path,
    )
    device = extra['device']
    print(f"[load] Model file: {extra.get('model_path')}")
    print(f"[eval] split: {extra.get('eval_split', 'all')}")

    metrics, predictions = predict_and_evaluate(
        model, data_loader, device,
        n_bootstrap=int(args.bootstrap_iters),
        bootstrap_alpha=float(args.bootstrap_alpha),
        bootstrap_seed=int(args.seed),
    )

    if args.output_dir:
        output_dir = Path(args.output_dir).expanduser().resolve()
    else:
        output_dir = Path(args.experiment_dir).expanduser().resolve() / f"{str(args.dataset).strip().lower()}_predict"
    output_dir.mkdir(parents=True, exist_ok=True)
    slug = slugify(f'{canonical_abbr}_{args.dataset}')
    scalar_metrics = metrics.get('metrics', {})

    print(f'Evaluation metrics [{canonical_abbr}]:')
    for key, value in scalar_metrics.items():
        print(f'  {key}: {value:.4f}')

    if args.save_predictions:
        pred_path = output_dir / f'{slug}_{timestamp}_predictions.csv'
        pd.DataFrame(predictions).to_csv(pred_path, index=False)
        print(f'Predictions written to {pred_path}')

    def _build_metric_record(m_dict, ci_dict):
        record = {
            'timestamp': timestamp,
            'drug': canonical_abbr,
            'result_column': result_column,
            'dataset': args.dataset,
            'split': str(extra.get('eval_split', 'all')),
            'model_path': str(model_path),
        }
        record.update({k: float(v) for k, v in m_dict.items()})
        for key, value in ci_dict.items():
            if isinstance(value, (list, tuple)) and len(value) == 2:
                record[f'{key}_ci_low'] = float(value[0])
                record[f'{key}_ci_high'] = float(value[1])
        csv_record = {
            'timestamp': timestamp, 'drug': canonical_abbr,
            'dataset': args.dataset, 'split': str(extra.get('eval_split', 'all')),
        }
        for mk in ['loss', 'acc', 'pre', 'rec', 'f1', 'spe', 'npv', 'auroc']:
            val_key = 'auc' if mk == 'auroc' and 'auc' in m_dict and 'auroc' not in m_dict else mk
            csv_record[mk] = float(record.get(val_key, float('nan')))
            csv_record[f'{mk}_ci_low'] = float(record.get(f'{val_key}_ci_low', float('nan')))
            csv_record[f'{mk}_ci_high'] = float(record.get(f'{val_key}_ci_high', float('nan')))
        return record, csv_record

    metric_record_csv = _build_metric_record(scalar_metrics, metrics.get('ci', {}))[1]
    if args.save_metrics:
        per_drug_csv_path = output_dir / f'{canonical_abbr}.csv'
        pd.DataFrame([metric_record_csv]).to_csv(per_drug_csv_path, index=False)
        print(f'Metrics CSV written to {per_drug_csv_path}')
    return metric_record_csv


def predict_and_evaluate(
    model: GeneSegmentDrugResistanceModel,
    data_loader: DataLoader,
    device: torch.device,
    *,
    n_bootstrap: int = 300,
    bootstrap_alpha: float = 0.95,
    bootstrap_seed: int = 42,
) -> Tuple[Dict[str, Any], List[Dict[str, Any]]]:
    eval_metrics, raw = evaluate_model(
        model, data_loader, device, class_weights=None, return_raw=True,
    )

    y_true = np.asarray(raw.get('y_true', []), dtype=int)
    y_pred = np.asarray(raw.get('y_pred', []), dtype=int)
    y_prob = np.asarray(raw.get('y_prob', []), dtype=float)
    sample_losses_arr = np.asarray(raw.get('sample_losses', []), dtype=float)
    strain_ids = np.asarray(raw.get('strain_ids', []), dtype=object)
    mic_pred_arr = np.asarray(raw.get('mic_pred', []), dtype=float)
    mic_log2_arr = np.asarray(raw.get('mic_log2', []), dtype=float)
    mic_avail_arr = np.asarray(raw.get('mic_available', []), dtype=float)

    predictions: List[Dict[str, Any]] = []
    for idx in range(y_true.shape[0]):
        row = {
            'strain_id': str(strain_ids[idx]) if idx < strain_ids.shape[0] else None,
            'label': int(y_true[idx]),
            'prediction': int(y_pred[idx]),
            'prob_resistant': float(y_prob[idx]),
            'mic_pred': float(mic_pred_arr[idx]) if idx < mic_pred_arr.shape[0] else float('nan'),
            'mic_log2': float(mic_log2_arr[idx]) if idx < mic_log2_arr.shape[0] else float('nan'),
            'mic_available': float(mic_avail_arr[idx]) if idx < mic_avail_arr.shape[0] else 0.0,
        }
        predictions.append(row)

    core_metrics = _compute_binary_metrics_from_arrays(y_true, y_pred, y_prob)
    metrics = {
        'loss': float(eval_metrics.get('loss', sample_losses_arr.mean() if sample_losses_arr.size else float('nan'))),
        'acc': float(core_metrics.get('acc', 0.0)),
        'pre': float(core_metrics.get('pre', 0.0)),
        'rec': float(core_metrics.get('rec', 0.0)),
        'f1': float(core_metrics.get('f1', 0.0)),
        'spe': float(core_metrics.get('spe', 0.0)),
        'npv': float(core_metrics.get('npv', 0.0)),
        'auroc': float(core_metrics.get('auroc', 0.0)),
    }
    ci = _bootstrap_ci_for_metrics(
        y_true=y_true, y_prob=y_prob, sample_losses=sample_losses_arr,
        n_bootstrap=int(n_bootstrap), alpha=float(bootstrap_alpha), seed=int(bootstrap_seed),
    )
    return {'metrics': metrics, 'ci': ci, 'n_samples': int(y_true.shape[0])}, predictions


def main():
    parser = argparse.ArgumentParser(description="Predict with scripts/model.py pipeline")
    parser.add_argument('--experiment_dir', type=str, required=True,
                        help='Experiment directory (must contain model_weights/ and model_config.json)')
    parser.add_argument('--data_root', type=str, default=str(_PACKAGE_ROOT / 'data'),
                        help='Data root containing final_result.csv/sz_result.csv and *_processed_input_rebuilt (default: <package root>/data)')
    parser.add_argument('--model_path', help='Trained model weights (.pth)')
    parser.add_argument('--drug', type=str, default='INH', help='Drug abbreviation; pass all to process every drug in turn')
    parser.add_argument('--dataset', type=str, choices=['final', 'sz'], default='final')
    parser.add_argument('--eval_split', type=str, default='test', choices=['all', 'train', 'val', 'test'])
    parser.add_argument('--label_files', nargs='+')
    parser.add_argument('--data_dirs', nargs='+')
    parser.add_argument('--gene_pool_heads', type=int, default=8)
    parser.add_argument('--sparse_gene_max_tokens', type=int, default=512)
    parser.add_argument('--batch_size', type=int, default=64)
    parser.add_argument('--max_samples', type=int, default=None)
    parser.add_argument('--use_gpu', type=int, nargs='?', const=0, default=0)
    parser.add_argument('--output_dir', type=str, default='')
    parser.add_argument('--save_predictions', action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument('--save_metrics', action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument('--mutation_af_min', type=float, default=None,
                        help='Override model_config.data_loader.mutation_af_filter.min_af for prediction data rebuilding.')
    parser.add_argument('--mutation_af_filter_missing', choices=['drop', 'keep'], default=None,
                        help='Override model_config.data_loader.mutation_af_filter.missing_policy.')
    parser.add_argument('--bootstrap_iters', type=int, default=300)
    parser.add_argument('--bootstrap_alpha', type=float, default=0.95)
    parser.add_argument('--seed', type=int, default=42)

    args = parser.parse_args()
    label_files, data_dirs = _resolve_paths(args)

    phenotype_df = pd.read_csv(label_files[0])
    result_columns = [col for col in phenotype_df.columns if col != 'Run']
    timestamp = datetime.now().strftime('%Y%m%d%H%M%S')

    experiment_dir = Path(args.experiment_dir).expanduser().resolve()

    if str(args.drug).strip().lower() == 'all':
        metric_records: List[Dict[str, Any]] = []
        for result_col, canonical_abbr in _list_predictable_drugs(label_files):
            try:
                model_path = _find_model_path(experiment_dir, canonical_abbr, args.dataset, None)
            except Exception as exc:
                print(f'[skip] {result_col} -> {canonical_abbr}: {exc}')
                continue
            print(f'[run] {result_col} -> {canonical_abbr} ; model={model_path.name}')
            metric_records.append(_run_single_drug(
                args=args, result_column=result_col,
                canonical_abbr=canonical_abbr, model_path=model_path, timestamp=timestamp,
            ))
        if args.save_metrics and metric_records:
            if args.output_dir:
                output_dir = Path(args.output_dir).expanduser().resolve()
            else:
                output_dir = experiment_dir / f"{str(args.dataset).strip().lower()}_predict"
            output_dir.mkdir(parents=True, exist_ok=True)
            metrics_csv = output_dir / f'batch_{args.dataset}_{timestamp}_metrics.csv'
            pd.DataFrame(metric_records).to_csv(metrics_csv, index=False)
            print(f'Batch metrics written to {metrics_csv}')
        return

    result_column, canonical_abbr = _resolve_prediction_drug(args.drug, result_columns)
    model_path = _find_model_path(experiment_dir, canonical_abbr, args.dataset, args.model_path)
    _run_single_drug(
        args=args, result_column=result_column,
        canonical_abbr=canonical_abbr, model_path=model_path, timestamp=timestamp,
    )


if __name__ == '__main__':
    main()

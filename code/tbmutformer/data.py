import sys, os as _os
_SCRIPT_DIR = _os.path.dirname(_os.path.abspath(__file__))
if _SCRIPT_DIR not in sys.path:
    sys.path.insert(0, _SCRIPT_DIR)

from config import *
from aa_init import *
from model import *

"""Data loading, preprocessing, gene segment handling."""
import time, ast, re, math, json, glob, importlib.util, random
import os
import numpy as np
from typing import List, Dict, Any, Tuple, Optional, Set
from pathlib import Path
import torch
from torch.utils.data import Dataset, DataLoader, Sampler
from datetime import datetime
import pandas as pd
from tqdm import tqdm
from sklearn.model_selection import train_test_split
import torch.nn.functional as F
import copy as _copy
import torch
from sklearn.model_selection import train_test_split


__all__ = [
    '_build_burden_route_lookup',
    '_derive_sample_aux_labels',
    '_event_lof_type_id',
    '_event_position_id',
    '_event_site_position',
    '_extract_strain_id_from_json_name',
    '_normalize_mutation_label',
    '_parse_literal_list',
    '_scan_burden_thresholds',
    '_summarize_sample_burden',
    'infer_gene_anchor_position',
    'load_genegrids_for_drug',
    'load_labels_and_analyze_structure',
    'load_processed_feature_vocabs',
    'load_template_positions',
    'preprocess_gene_segments',
    'resolve_drug_abbreviations',
    'split_stratified',
]

def _summarize_sample_burden(strains_data: List[Dict[str, Any]], split_name: str) -> pd.DataFrame:
    rows: List[Dict[str, Any]] = []
    for strain in strains_data:
        mut_count = 0
        site_count = 0
        wt_placeholder_count = 0
        total_event_count = 0
        gene_count = 0
        for segment in strain.get('gene_segments', []):
            gene_count += 1
            events = segment.get('events') or []
            if events:
                total_event_count += len(events)
                for event in events:
                    if _safe_is_wt_event(event):
                        wt_placeholder_count += 1
                        continue
                    mut_count += 1
                    site_count += 1
            else:
                codes = segment.get('codes') or []
                if codes:
                    total_event_count += len(codes)
                    for code in codes:
                        desc = parse_3digit_code(int(code)) if isinstance(code, (int, np.integer)) else None
                        if desc is not None and int(desc[0]) == 0:
                            wt_placeholder_count += 1
                            continue
                        mut_count += 1
                        site_count += 1
        rows.append({
            'split': split_name,
            'strain_id': str(strain.get('strain_id')),
            'label': int(strain.get('label', -1)),
            'total_mut_count': int(mut_count),
            'total_site_count': int(site_count),
            'total_wt_placeholder_count': int(wt_placeholder_count),
            'total_gene_count': int(gene_count),
            'total_event_count': int(total_event_count),
            'has_any_burden': bool(mut_count > 0),
        })
    burden_df = pd.DataFrame(rows)
    if not burden_df.empty:
        burden_df['wt_event_to_mut_ratio'] = np.where(
            burden_df['total_mut_count'] > 0,
            burden_df['total_wt_placeholder_count'] / burden_df['total_mut_count'],
            np.nan,
        )
    else:
        burden_df['wt_event_to_mut_ratio'] = []
    return burden_df

def _scan_burden_thresholds(sample_df: pd.DataFrame) -> Dict[str, Any]:
    if sample_df.empty:
        return {
            'overall_r_rate': float('nan'),
            'auc_burden_to_r': float('nan'),
            'pearson_burden_label': float('nan'),
            'spearman_burden_label': float('nan'),
            'easy_thr': float('nan'),
            'easy_cov': float('nan'),
            'easy_r_rate': float('nan'),
            'easy_r_lift_vs_overall': float('nan'),
            'hard_thr': float('nan'),
            'hard_cov': float('nan'),
            'hard_r_rate': float('nan'),
            'hard_r_lift_vs_overall': float('nan'),
            'recommendation': 'burden_weak_aux_only',
        }

    work = sample_df[['strain_id', 'label', 'total_mut_count']].copy()
    work['label'] = work['label'].astype(int)
    work['total_mut_count'] = work['total_mut_count'].astype(int)
    overall_r_rate = float(work['label'].mean())
    burdens = work['total_mut_count'].to_numpy(dtype=float)
    labels = work['label'].to_numpy(dtype=int)
    try:
        auc_burden_to_r = float(roc_auc_score(labels, burdens))
    except Exception:
        auc_burden_to_r = float('nan')
    try:
        pearson_burden_label = float(np.corrcoef(burdens, labels)[0, 1]) if len(work) > 1 else float('nan')
    except Exception:
        pearson_burden_label = float('nan')
    try:
        spearman_burden_label = float(pd.Series(burdens).corr(pd.Series(labels), method='spearman')) if len(work) > 1 else float('nan')
    except Exception:
        spearman_burden_label = float('nan')

    unique_burdens = sorted(set(int(v) for v in work['total_mut_count'].tolist()))
    candidate_rows: List[Dict[str, Any]] = []
    min_cov = 0.1
    for easy_thr in unique_burdens:
        hard_thr = easy_thr + 1
        easy_mask = work['total_mut_count'] <= easy_thr
        hard_mask = work['total_mut_count'] >= hard_thr
        if not bool(easy_mask.any()) or not bool(hard_mask.any()):
            continue
        easy_cov = float(easy_mask.mean())
        hard_cov = float(hard_mask.mean())
        if easy_cov < min_cov or hard_cov < min_cov:
            continue
        easy_rate = float(work.loc[easy_mask, 'label'].mean())
        hard_rate = float(work.loc[hard_mask, 'label'].mean())
        easy_lift = float(easy_rate / overall_r_rate) if overall_r_rate > 0 else float('nan')
        hard_lift = float(hard_rate / overall_r_rate) if overall_r_rate > 0 else float('nan')
        score = (overall_r_rate - easy_rate) + (hard_rate - overall_r_rate) + 0.1 * (easy_cov + hard_cov)
        candidate_rows.append({
            'easy_thr': float(easy_thr),
            'hard_thr': float(hard_thr),
            'easy_cov': easy_cov,
            'hard_cov': hard_cov,
            'easy_r_rate': easy_rate,
            'hard_r_rate': hard_rate,
            'easy_r_lift_vs_overall': easy_lift,
            'hard_r_lift_vs_overall': hard_lift,
            'score': float(score),
        })

    if candidate_rows:
        candidate_df = pd.DataFrame(candidate_rows)
        eligible = candidate_df[(candidate_df['easy_r_rate'] <= overall_r_rate) & (candidate_df['hard_r_rate'] >= overall_r_rate)]
        if eligible.empty:
            chosen = candidate_df.sort_values(['score', 'hard_r_rate', 'easy_r_rate'], ascending=[False, False, True]).iloc[0]
        else:
            chosen = eligible.sort_values(['score', 'hard_r_rate', 'easy_r_rate'], ascending=[False, False, True]).iloc[0]
    else:
        chosen = pd.Series({
            'easy_thr': float(unique_burdens[len(unique_burdens) // 3]) if unique_burdens else float('nan'),
            'hard_thr': float(unique_burdens[min(len(unique_burdens) - 1, (2 * len(unique_burdens)) // 3)]) if unique_burdens else float('nan'),
            'easy_cov': float('nan'),
            'hard_cov': float('nan'),
            'easy_r_rate': float('nan'),
            'hard_r_rate': float('nan'),
            'easy_r_lift_vs_overall': float('nan'),
            'hard_r_lift_vs_overall': float('nan'),
            'score': float('nan'),
        })

    easy_thr = float(chosen.get('easy_thr', float('nan')))
    hard_thr = float(chosen.get('hard_thr', float('nan')))
    recommendation = 'burden_weak_aux_only'
    if np.isfinite(auc_burden_to_r) and auc_burden_to_r >= 0.75:
        recommendation = 'use_burden_thresholds'
    elif np.isfinite(auc_burden_to_r) and auc_burden_to_r >= 0.62:
        recommendation = 'use_burden_as_auxiliary'

    return {
        'overall_r_rate': overall_r_rate,
        'auc_burden_to_r': auc_burden_to_r,
        'pearson_burden_label': pearson_burden_label,
        'spearman_burden_label': spearman_burden_label,
        'easy_thr': easy_thr,
        'easy_cov': float(chosen.get('easy_cov', float('nan'))),
        'easy_r_rate': float(chosen.get('easy_r_rate', float('nan'))),
        'easy_r_lift_vs_overall': float(chosen.get('easy_r_lift_vs_overall', float('nan'))),
        'hard_thr': hard_thr,
        'hard_cov': float(chosen.get('hard_cov', float('nan'))),
        'hard_r_rate': float(chosen.get('hard_r_rate', float('nan'))),
        'hard_r_lift_vs_overall': float(chosen.get('hard_r_lift_vs_overall', float('nan'))),
        'recommendation': recommendation,
    }

def _build_burden_route_lookup(sample_df: pd.DataFrame, easy_thr: float, hard_thr: float) -> Dict[str, str]:
    lookup: Dict[str, str] = {}
    for _, row in sample_df.iterrows():
        burden = float(row.get('total_mut_count', np.nan))
        if not np.isfinite(burden):
            route = 'unavailable'
        elif burden <= easy_thr:
            route = 'easy'
        elif burden >= hard_thr:
            route = 'hard'
        else:
            route = 'middle'
        lookup[str(row.get('strain_id'))] = route
    return lookup

def _normalize_mutation_label(text: Any) -> str:
    label = str(text or '').strip().upper()
    if label in {'', 'NAN', 'NONE'}:
        return ''
    if label in {'WT', 'REF', '.', '[WT]'}:
        return 'REF'
    return label

def _event_site_position(event: Dict[str, Any], fallback_index_1based: int) -> int:
    for key in ('site_index_1based', 'aa_position_1based', 'event_anchor_value'):
        val = event.get(key)
        try:
            iv = int(val)
            if iv > 0:
                return iv
        except Exception:
            continue
    return int(max(1, fallback_index_1based))

def split_stratified(
    all_strains_data: List[Dict[str, Any]],
    train_ratio: float = 0.6,
    val_ratio: float = 0.2,
    test_ratio: float = 0.2,
    seed: int = 42,
) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]], List[Dict[str, Any]]]:
    if not all_strains_data:
        raise ValueError('No samples available for splitting')

    ratio_sum = train_ratio + val_ratio + test_ratio
    if abs(ratio_sum - 1.0) > 1e-8:
        raise ValueError(f'Split ratios must sum to 1.0; got {ratio_sum}')

    # Only S/R samples take part in binary stratification; I samples stay in the data for the auxiliary MIC task.
    # Stratify by label_bin only (no lineage) to match the split strategy of earlier experiments.
    def _label_bin_for_split(d: Dict[str, Any]) -> int:
        if 'label_bin' in d:
            try:
                lbl = int(d['label_bin'])
                return lbl if lbl in (0, 1) else -1
            except Exception:
                return -1
        try:
            label_val = float(d.get('label', float('nan')))
            return int(label_val) if label_val in (0.0, 1.0) else -1
        except Exception:
            return -1

    def _build_safe_strata(data: List[Dict[str, Any]], test_fraction: float) -> Optional[List[str]]:
        labels = [_label_bin_for_split(d) for d in data]
        sr_labels_only = [lbl for lbl in labels if lbl in (0, 1)]
        if not _can_stratify(sr_labels_only):
            return None

        strata = [str(lbl) if lbl in (0, 1) else 'I_or_unlabeled' for lbl in labels]
        counts = pd.Series(strata).value_counts().to_dict()
        if min(counts.values()) < 2:
            return None

        n_classes = len(counts)
        n_test = int(math.ceil(len(data) * float(test_fraction)))
        n_train = len(data) - n_test
        if n_classes > min(n_train, n_test):
            return None
        return strata

    stratify_all = _build_safe_strata(all_strains_data, 1.0 - train_ratio)

    train_data, remain_data = train_test_split(
        all_strains_data,
        test_size=(1.0 - train_ratio),
        stratify=stratify_all,
        random_state=seed,
    )

    remain_ratio = val_ratio + test_ratio
    remain_test_fraction = test_ratio / remain_ratio if remain_ratio > 0 else 0.0
    stratify_remain = _build_safe_strata(remain_data, remain_test_fraction) if remain_ratio > 0 else None
    if remain_ratio <= 0:
        val_data = []
        test_data = []
    else:
        test_size = test_ratio / remain_ratio
        val_data, test_data = train_test_split(
            remain_data,
            test_size=test_size,
            stratify=stratify_remain,
            random_state=seed,
        )

    random.Random(seed).shuffle(train_data)
    random.Random(seed + 1).shuffle(val_data)
    random.Random(seed + 2).shuffle(test_data)

    return train_data, val_data, test_data

def load_processed_feature_vocabs(processed_input_root: Path) -> Dict[str, Any]:
    vocab_path = processed_input_root / 'feature_vocabs.json'
    if not vocab_path.exists():
        raise FileNotFoundError(f'Feature vocab file not found: {vocab_path}')

    with open(vocab_path, 'r', encoding='utf-8') as f:
        payload = json.load(f)

    aa_ref_vocab = dict(payload.get('aa_ref_vocab', {}))
    aa_alt_vocab = dict(payload.get('aa_alt_vocab', {}))
    event_type_vocab = dict(payload.get('event_type_vocab', {}))
    nt_signature_vocab = dict(payload.get('nt_signature_vocab', {}))
    if not aa_ref_vocab or not aa_alt_vocab or not event_type_vocab or not nt_signature_vocab:
        raise ValueError(f'Feature vocab file is missing required fields: {vocab_path}')

    return {
        'token_vocab': dict(EVENT_TOKEN_VOCAB),
        'aa_ref_vocab': aa_ref_vocab,
        'aa_alt_vocab': aa_alt_vocab,
        'event_type_vocab': event_type_vocab,
        'nt_signature_vocab': nt_signature_vocab,
        'aa_ref_pad_id': int(aa_ref_vocab.get('[PAD]', 0)),
        'aa_alt_pad_id': int(aa_alt_vocab.get('[PAD]', 0)),
        'event_type_pad_id': int(len(event_type_vocab)),
        'nt_signature_pad_id': int(nt_signature_vocab.get('[PAD]', 0)),
        'token_vocab_size': int(len(EVENT_TOKEN_VOCAB)),
        'aa_ref_vocab_size': int(len(aa_ref_vocab)),
        'aa_alt_vocab_size': int(len(aa_alt_vocab)),
        'event_type_vocab_size': int(len(event_type_vocab) + 1),
        'nt_signature_vocab_size': int(len(nt_signature_vocab)),
    }

def resolve_drug_abbreviations(drug_key: str, available_result_cols: List[str]) -> Tuple[str, str]:
    """Resolve the result-file column name and canonical abbreviation from the input drug abbreviation."""
    key = drug_key.upper()
    if key in available_result_cols:
        result_col = key
        class_abbr = RESULT_TO_CLASS_ABBR.get(key, key)
        return result_col, class_abbr
    if key in CLASS_TO_RESULT_ABBR:
        result_col = CLASS_TO_RESULT_ABBR[key]
        if result_col not in available_result_cols:
            raise ValueError(f"Result column {result_col} for drug {key} is not present in the phenotype table")
        return result_col, key
    # Finally, fall back to a result-column alias if one exists
    alias_col = RESULT_TO_CLASS_ABBR.get(key)
    if alias_col and alias_col in available_result_cols:
        return alias_col, key
    raise ValueError(f"Could not resolve drug abbreviation {drug_key}. Please verify the input. Available columns: {', '.join(available_result_cols)}")

def _parse_literal_list(raw_value: Any) -> List[Any]:
    if isinstance(raw_value, list):
        return raw_value
    try:
        parsed = ast.literal_eval(str(raw_value))
    except (ValueError, SyntaxError):
        return []
    if isinstance(parsed, (list, tuple, set)):
        return list(parsed)
    if pd.isna(parsed):
        return []
    return [parsed]

def load_genegrids_for_drug(drug_abbr: str, certain_weight: float = 1.0,
                            uncertain_weight: float = 0.7) -> Tuple[List[str], Dict[str, float], Dict[str, Tuple[int, int]], Dict[str, int]]:
    """Select from the drug_genegrid file the GeneGrid entries (and weights) whose drug_match includes the target drug."""
    df = pd.read_csv(drug_genegrid_file, encoding='gb18030')
    target = drug_abbr.upper()
    genes: List[str] = []
    weights: Dict[str, float] = {}
    positions: Dict[str, Tuple[int, int]] = {}
    directions: Dict[str, int] = {}

    for _, row in df.iterrows():
        matches = {
            str(item).strip().strip("'\"").upper()
            for item in _parse_literal_list(row.get('drug_match', []))
            if str(item).strip()
        }
        if target not in matches:
            continue

        gene = canonicalize_genegrid_name(row['GenGrid'])
        if not gene:
            continue
        if gene not in genes:
            genes.append(gene)

        try:
            start = int(row['start'])
            end = int(row['end'])
        except (KeyError, TypeError, ValueError):
            start, end = -1, -1
        positions[gene] = (start, end)

        raw_direction = row.get('Direction', row.get('direction', 1))
        try:
            direction = int(raw_direction)
        except (TypeError, ValueError):
            direction = 1
        directions[gene] = 1 if direction == 1 else 0

        type_tokens = [
            str(item).strip().strip("'\"").lower()
            for item in _parse_literal_list(row.get('type', []))
            if str(item).strip()
        ]
        is_certain = any(token == 'certain' for token in type_tokens)
        weights[gene] = certain_weight if is_certain else uncertain_weight

    if not genes:
        raise ValueError(f"No GeneGrid entry for drug {drug_abbr} was found in {drug_genegrid_file}")

    return genes, weights, positions, directions

def load_template_positions(
    snp_count_file: str,
    allowed_genegrids: Optional[Set[str]] = None,
) -> Dict[str, List[int]]:
    df = pd.read_csv(snp_count_file, usecols=['Position', 'GeneGrid'])
    allowed_set = set(allowed_genegrids) if allowed_genegrids is not None else None
    positions_by_gene: Dict[str, List[int]] = {}
    for _, row in df.iterrows():
        gene_name = canonicalize_genegrid_name(row['GeneGrid'])
        if allowed_set is not None and gene_name not in allowed_set:
            continue
        try:
            pos = int(row['Position'])
        except (TypeError, ValueError):
            continue
        positions_by_gene.setdefault(gene_name, []).append(pos)
    return positions_by_gene

def infer_gene_anchor_position(
    gene_name: str,
    template_positions: List[int],
    gene_coordinate_map: Optional[Dict[str, Tuple[int, int]]] = None,
) -> int:
    if template_positions:
        return int(template_positions[0])
    if gene_coordinate_map is not None:
        start, end = gene_coordinate_map.get(gene_name, (-1, -1))
        if isinstance(start, int) and start > 0:
            return int(start)
        if isinstance(end, int) and end > 0:
            return int(end)
    return SPECIAL_POSITION_ID

def _extract_strain_id_from_json_name(file_path: str) -> Optional[str]:
    """Extract strain_id from annotated or augmented JSON filename.

    Expected patterns:
      - annotated_<strain_id>_var_filtered_reshaped.json
      - AugSample_NNNNN.json
    """
    basename = os.path.basename(file_path)
    # Real samples
    match = re.match(r"^annotated_(.+?)_var_filtered_reshaped\.json$", basename)
    if match:
        return str(match.group(1))
    # Augmented samples
    match = re.match(r"^(AugSample_\d+)\.json$", basename)
    if match:
        return str(match.group(1))
    return None

def _event_position_id(event: Dict[str, Any], gene_start: Optional[int] = None) -> int:
    """Return the within-gene relative position of an event (gene_start takes precedence).

    If gene_start is given, return genome_position - gene_start:
      negative = upstream of the gene (promoter region)
      positive = inside the coding region

    Without gene_start, fall back to the absolute genome position.
    """
    genome_pos = None
    for key in ('genome_position', 'event_anchor_value', 'site_index_1based'):
        value = event.get(key)
        try:
            genome_pos = int(value)
        except (TypeError, ValueError):
            continue
        if genome_pos is not None and genome_pos > 0:
            break

    if genome_pos is not None and genome_pos > 0:
        if gene_start is not None:
            return genome_pos - int(gene_start)
        return genome_pos

    # aa_position fallback (only for coding-region events without genome_position)
    for key in ('aa_position_1based',):
        value = event.get(key)
        try:
            pos = int(value)
        except (TypeError, ValueError):
            continue
        if pos is not None and pos > 0:
            return pos
    return SPECIAL_POSITION_ID

def _event_lof_type_id(event: Dict[str, Any]) -> int:
    raw_lof_type = event.get('lof_site_type', 0)
    try:
        lof_type_id = int(raw_lof_type)
    except (TypeError, ValueError):
        lof_type_id = 0
    if 1 <= lof_type_id < NUM_LOF_TYPES:
        return int(lof_type_id)

    event_type = str(event.get('event_type', '')).strip().lower()
    return int(LOF_EVENT_TYPE_TO_ID.get(event_type, 0))

def _derive_sample_aux_labels(strain_gene_segments: List[Dict[str, Any]]) -> Dict[str, int]:
    lof_types_seen: Set[int] = set()
    total_mutations = 0
    mutated_gene_count = 0
    any_gene_disruption = False

    for segment in strain_gene_segments:
        mutation_count = int(segment.get('mutation_count', 0))
        if mutation_count > 0:
            mutated_gene_count += 1
        total_mutations += mutation_count

        seg_lof_types = [
            int(x) for x in (segment.get('lof_types') or [])
            if isinstance(x, (int, np.integer)) and 1 <= int(x) < NUM_LOF_TYPES
        ]
        for lof_type in seg_lof_types:
            lof_types_seen.add(int(lof_type))

        seg_has_lof = bool(segment.get('has_lof', False)) or bool(seg_lof_types)
        if seg_has_lof or mutation_count >= 2:
            any_gene_disruption = True

    lof_label = 0
    for lof_type in LOF_PRIORITY:
        if lof_type in lof_types_seen:
            lof_label = int(lof_type)
            break

    if total_mutations <= 1:
        pattern_type_label = 0
    elif mutated_gene_count <= 1:
        pattern_type_label = 1
    else:
        pattern_type_label = 2

    return {
        'lof_label': int(lof_label),
        'gene_disruption_label': int(1 if any_gene_disruption else 0),
        'pattern_type_label': int(pattern_type_label),
    }

def load_labels_and_analyze_structure(label_files, data_dirs, drug_column: str,
                                      allowed_genegrids: Optional[Set[str]] = None,
                                      lineage_column: str = 'L_result',
                                      patric_column: str = 'patric',
                                      template_positions_by_gene: Optional[Dict[str, List[int]]] = None,
                                      gene_coordinate_map: Optional[Dict[str, Tuple[int, int]]] = None):
    """Load labels for the given drug and derive the gene structure from final_processed_input JSON samples."""
    labels = {}
    lineage_map = {}
    patric_map: Dict[str, bool] = {}
    for lf in label_files:
        df = read_phenotype_csv(lf)
        for _, row in df.iterrows():
            strain_id = str(row['Run'])
            value = str(row[drug_column]).strip().upper()
            if value == 'S':
                labels[strain_id] = 0
            elif value == 'R':
                labels[strain_id] = 1
            elif value == 'I':
                labels[strain_id] = 2  # MIC intermediate: excluded from binary classification, used for MIC regression
            # CONFLICT / empty / other values are ignored
            if lineage_column and lineage_column in df.columns:
                raw_lineage = row.get(lineage_column)
                if pd.notna(raw_lineage):
                    try:
                        lineage_value = int(raw_lineage)
                    except (TypeError, ValueError):
                        continue
                    if 1 <= lineage_value <= 4:
                        lineage_map[strain_id] = lineage_value
            if patric_column and patric_column in df.columns:
                patric_map[strain_id] = _to_bool(row.get(patric_column, False))

    # Only JSON samples are supported: collect annotated_*.json from the samples directories
    sample_files: List[str] = []
    for dd in data_dirs:
        if not os.path.exists(dd):
            continue
        pattern = os.path.join(dd, 'annotated_*_var_filtered_reshaped.json')
        for file_path in sorted(glob.glob(pattern)):
            sid = _extract_strain_id_from_json_name(file_path)
            if sid is None:
                continue
            if sid in labels:
                sample_files.append(file_path)

    if not sample_files:
        raise ValueError('No JSON sample files matched the labels; please check whether final_processed_input/samples is consistent with the label file')

    # Use the first sample as the gene-structure template
    first_file = sample_files[0]
    with open(first_file, 'r', encoding='utf-8') as f:
        sample_json = json.load(f)

    genes: List[Dict[str, Any]] = []
    allowed_set = set(allowed_genegrids) if allowed_genegrids is not None else None
    seen: Set[str] = set()
    for gene_entry in sample_json.get('genes', []):
        gene_name = canonicalize_genegrid_name(gene_entry.get('gene_name', ''))
        if not gene_name:
            continue
        if allowed_set is not None and gene_name not in allowed_set:
            continue
        if gene_name in seen:
            continue
        seen.add(gene_name)

        events = gene_entry.get('events', [])
        template_positions = list((template_positions_by_gene or {}).get(gene_name, []))
        genes.append({
            'name': gene_name,
            'length': max(1, int(len(events))),
            'template_positions': template_positions,
            'anchor_position': infer_gene_anchor_position(gene_name, template_positions, gene_coordinate_map),
        })

    if not genes:
        raise ValueError(f'No drug-relevant gene segments were found in sample {first_file}; please check the GeneGrid and JSON fields')
    
    return labels, genes, sample_files, lineage_map, patric_map

def preprocess_gene_segments(data_dir, sample_files, labels, genes, feature_vocabs,
                             allowed_genegrids: Optional[Set[str]] = None,
                             max_gene_length=512,
                             gene_weights: Optional[Dict[str, float]] = None,
                             lineage_map: Optional[Dict[str, Any]] = None,
                             patric_map: Optional[Dict[str, bool]] = None,
                             max_samples: Optional[int] = None,
                             flatten_to_single_sequence: bool = False,
                             mic_lookup: Optional[Dict[str, Dict[str, Any]]] = None,
                             drug_abbr: str = '',
                             gene_positions: Optional[Dict[str, Tuple[int, int]]] = None,
                             mutation_af_min: Optional[float] = None,
                             mutation_af_filter_missing: str = 'drop'):
    """Convert final_processed_input JSON samples into per-sample gene-segment representations."""
    if allowed_genegrids is not None:
        allowed_genegrids = set(allowed_genegrids)
    gene_weights = gene_weights or {}
    lineage_map = lineage_map or {}
    patric_map = patric_map or {}
    mic_lookup = mic_lookup or {}
    drug_upper = str(drug_abbr).upper()
    af_filter_enabled = mutation_af_min is not None
    af_filter_min = float(mutation_af_min) if af_filter_enabled else None
    if af_filter_enabled and not (0.0 <= af_filter_min <= 1.0):
        raise ValueError(f'mutation_af_min must be in [0, 1], got {mutation_af_min}')
    af_filter_missing_policy = str(mutation_af_filter_missing or 'drop').strip().lower()
    if af_filter_missing_policy not in {'drop', 'keep'}:
        raise ValueError(
            f"mutation_af_filter_missing must be 'drop' or 'keep', got {mutation_af_filter_missing!r}"
        )
    gene_template_meta = {gene['name']: gene for gene in genes}
    gene_positions = gene_positions or {}
    all_strains_data = []
    token_vocab = feature_vocabs['token_vocab']
    aa_ref_vocab = feature_vocabs['aa_ref_vocab']
    aa_alt_vocab = feature_vocabs['aa_alt_vocab']
    event_type_vocab = feature_vocabs['event_type_vocab']
    nt_signature_vocab = feature_vocabs['nt_signature_vocab']
    gene_tag_vocab = {gene['name']: idx + 1 for idx, gene in enumerate(genes)}
    aa_ref_pad_id = feature_vocabs['aa_ref_pad_id']
    aa_alt_pad_id = feature_vocabs['aa_alt_pad_id']
    event_type_pad_id = feature_vocabs['event_type_pad_id']
    nt_signature_pad_id = feature_vocabs['nt_signature_pad_id']

    for filename in tqdm(
        sample_files,
        desc="Processing files",
        ncols=100,
        leave=False,
        disable=_tqdm_disable_for_logging(),
    ):
        if max_samples is not None and max_samples > 0 and len(all_strains_data) >= max_samples:
            break
        strain_id = _extract_strain_id_from_json_name(filename)
        if not strain_id:
            continue
        if strain_id not in labels:
            continue

        lineage_value = lineage_map.get(strain_id, 0)
        patric_value = bool(patric_map.get(strain_id, False))
        if lineage_value not in {0, 1, 2, 3, 4}:
            lineage_value = 0

        label = labels[strain_id]
        file_path = filename  # already a full path

        with open(file_path, 'r', encoding='utf-8') as f:
            sample_json = json.load(f)
        strain_id = str(sample_json.get('strain_id', strain_id))
        if strain_id not in labels:
            continue

        strain_gene_segments = []

        for gene_entry in sample_json.get('genes', []):
            gene_name = canonicalize_genegrid_name(gene_entry.get('gene_name', ''))
            if not gene_name:
                continue

            if allowed_genegrids is not None and gene_name not in allowed_genegrids:
                continue

            events = gene_entry.get('events', [])
            # Guard: drop possible None entries so that events contains only dicts
            if isinstance(events, list):
                events = [e for e in events if isinstance(e, dict)]
            if af_filter_enabled and isinstance(events, list) and events:
                filtered_events: List[Dict[str, Any]] = []
                for evt in events:
                    evt_type = str(evt.get('event_type', '')).strip().lower()
                    if evt_type == 'wt':
                        filtered_events.append(evt)
                        continue
                    evt_af_missing = bool(evt.get('af_missing', False)) or ('af' not in evt)
                    if evt_af_missing:
                        if af_filter_missing_policy == 'keep':
                            filtered_events.append(evt)
                        continue
                    try:
                        evt_af = float(evt.get('af', 0.0))
                    except Exception:
                        evt_af = float('nan')
                    if np.isfinite(evt_af) and evt_af >= af_filter_min:
                        filtered_events.append(evt)
                events = filtered_events
            if isinstance(events, list) and events:
                wt_events = [evt for evt in events if str(evt.get('event_type', '')).strip().lower() == 'wt']
                non_wt_events = [evt for evt in events if str(evt.get('event_type', '')).strip().lower() != 'wt']
                if wt_events and non_wt_events:
                    # WT and mutation events coexist: keep only WT (the gene has no resistance-associated mutation)
                    events = [wt_events[0]]
                elif wt_events:
                    events = [wt_events[0]]
                else:
                    events = sorted(events, key=lambda e: _event_position_id(e))
            event_token_ids: List[int] = []
            event_positions: List[int] = []
            aa_ref_ids: List[int] = []
            aa_alt_ids: List[int] = []
            event_type_ids: List[int] = []
            nt_signature_ids: List[List[int]] = []
            af_values: List[float] = []
            af_missing_values: List[float] = []

            # Gene start position, used to compute within-gene relative positions
            gene_start = gene_positions.get(gene_name, (None,))[0] if gene_positions else None

            for event in events:
                event_type = str(event.get('event_type', 'wt')).strip().lower()
                if not event_type:
                    event_type = 'wt'

                aa_ref_id = int(event.get('aa_ref_id', aa_ref_vocab.get('[UNK]', aa_ref_pad_id)))
                aa_alt_id = int(event.get('aa_alt_id', aa_alt_vocab.get('[UNK]', aa_alt_pad_id)))
                resolved_event_type_id = int(event.get('event_type_id', event_type_vocab.get(event_type, event_type_pad_id)))
                nt_signature_unk_id = nt_signature_vocab.get('[UNK]', nt_signature_vocab.get('UNK', nt_signature_pad_id))
                nt_signature_id = int(event.get('nt_signature_id', nt_signature_unk_id))
                raw_nt_slot_ids = event.get('nt_signature_slot_ids', event.get('nt_signature_ids'))
                if isinstance(raw_nt_slot_ids, (list, tuple)) and len(raw_nt_slot_ids) == 3:
                    nt_signature_slot_ids = [int(x) for x in raw_nt_slot_ids]
                else:
                    nt_signature_slot_ids = [nt_signature_pad_id, nt_signature_id, nt_signature_pad_id]
                position_id = _event_position_id(event, gene_start=gene_start)

                if event_type == 'wt':
                    event_token_ids = [token_vocab['WT']]
                    event_positions = [SPECIAL_POSITION_ID]
                    aa_ref_ids = [aa_ref_id]
                    aa_alt_ids = [aa_alt_id]
                    event_type_ids = [resolved_event_type_id]
                    nt_signature_ids = [nt_signature_slot_ids]
                    af_values = [0.0]
                    af_missing_values = [1.0]
                    break

                # Multi-level event token: map event_type to severity-tiered token
                mutation_token_id = event_type_to_event_token_id(event_type)
                event_token_ids.append(mutation_token_id)
                event_positions.append(position_id)
                aa_ref_ids.append(aa_ref_id)
                aa_alt_ids.append(aa_alt_id)
                event_type_ids.append(resolved_event_type_id)
                nt_signature_ids.append(nt_signature_slot_ids)
                try:
                    af_value = float(event.get('af', 0.0))
                    if not np.isfinite(af_value):
                        af_value = 0.0
                except Exception:
                    af_value = 0.0
                af_value = float(min(1.0, max(0.0, af_value)))
                af_missing_values.append(1.0 if bool(event.get('af_missing', False)) else 0.0)
                af_values.append(af_value)

            template_meta = gene_template_meta.get(gene_name, {})

            mutation_budget = max(1, max_gene_length - 2)
            if len(event_token_ids) > mutation_budget:
                print(f"[Warning] Gene {gene_name} event tokens truncated: {len(event_token_ids)} -> {mutation_budget}")
                event_token_ids = event_token_ids[:mutation_budget]
                event_positions = event_positions[:mutation_budget]
                aa_ref_ids = aa_ref_ids[:mutation_budget]
                aa_alt_ids = aa_alt_ids[:mutation_budget]
                event_type_ids = event_type_ids[:mutation_budget]
                nt_signature_ids = nt_signature_ids[:mutation_budget]
                af_values = af_values[:mutation_budget]
                af_missing_values = af_missing_values[:mutation_budget]

            # Keep raw event metadata aligned with encoded event tokens.
            events = list(events[:len(event_token_ids)]) if isinstance(events, list) else []
            segment_lof_types = sorted({
                int(_event_lof_type_id(event))
                for event in events
                if int(_event_lof_type_id(event)) > 0
            })
            gene_tokens = [token_vocab['CLS']] + event_token_ids + [token_vocab['EOS']]
            gene_position_ids = [SPECIAL_POSITION_ID] + event_positions + [SPECIAL_POSITION_ID]
            gene_aa_ref_ids = [aa_ref_pad_id] + aa_ref_ids + [aa_ref_pad_id]
            gene_aa_alt_ids = [aa_alt_pad_id] + aa_alt_ids + [aa_alt_pad_id]
            gene_event_type_ids = [event_type_pad_id] + event_type_ids + [event_type_pad_id]
            gene_nt_signature_ids = [[nt_signature_pad_id, nt_signature_pad_id, nt_signature_pad_id]] + nt_signature_ids + [[nt_signature_pad_id, nt_signature_pad_id, nt_signature_pad_id]]
            gene_af_values = [0.0] + af_values + [0.0]
            gene_af_missing = [1.0] + af_missing_values + [1.0]
            gene_tag_id = int(gene_tag_vocab.get(gene_name, 0))
            gene_tag_ids = [0] + ([gene_tag_id] * len(event_token_ids)) + [0]
            attention_mask = [1] * len(gene_tokens)
            weight = float(gene_weights.get(gene_name, 1.0))
            mutation_count = int(sum(1 for token_id in event_token_ids if token_id in ALL_EVENT_TOKEN_IDS))

            strain_gene_segments.append({
                'gene_name': gene_name,
                'input_ids': np.array(gene_tokens, dtype=np.int64),
                'attention_mask': np.array(attention_mask, dtype=np.int64),
                'position_ids': np.array(gene_position_ids, dtype=np.int64),
                'aa_ref_ids': np.array(gene_aa_ref_ids, dtype=np.int64),
                'aa_alt_ids': np.array(gene_aa_alt_ids, dtype=np.int64),
                'event_type_ids': np.array(gene_event_type_ids, dtype=np.int64),
                'nt_signature_ids': np.array(gene_nt_signature_ids, dtype=np.int64),
                'af_values': np.array(gene_af_values, dtype=np.float32),
                'af_missing': np.array(gene_af_missing, dtype=np.float32),
                'gene_tag_ids': np.array(gene_tag_ids, dtype=np.int64),
                'events': events,
                'lof_types': segment_lof_types,
                'has_lof': bool(segment_lof_types),
                'event_positions': np.array(event_positions, dtype=np.int64),
                'mutation_count': mutation_count,
                'weight': weight,
                'gene_disruption_score': float(_compute_gene_disruption_score(events)),
            })

        if strain_gene_segments:
            flat_gene_segments: List[Dict[str, Any]] = []
            if flatten_to_single_sequence:
                flat_input_ids: List[int] = [token_vocab['CLS']]
                flat_attention_mask: List[int] = [1]
                flat_position_ids: List[int] = [SPECIAL_POSITION_ID]
                flat_aa_ref_ids: List[int] = [aa_ref_pad_id]
                flat_aa_alt_ids: List[int] = [aa_alt_pad_id]
                flat_event_type_ids: List[int] = [event_type_pad_id]
                flat_nt_signature_ids: List[List[int]] = [[nt_signature_pad_id, nt_signature_pad_id, nt_signature_pad_id]]
                flat_af_values: List[float] = [0.0]
                flat_af_missing: List[float] = [1.0]
                flat_gene_tag_ids: List[int] = [0]
                flat_event_positions: List[int] = []
                flat_gene_names: List[str] = []
                flat_events: List[Dict[str, Any]] = []
                flat_mutation_count = 0

                for segment in strain_gene_segments:
                    if int(segment.get('mutation_count', 0)) <= 0:
                        continue
                    inner_input_ids = list(np.asarray(segment['input_ids'])[1:-1].tolist())
                    inner_position_ids = list(np.asarray(segment['position_ids'])[1:-1].tolist())
                    inner_aa_ref_ids = list(np.asarray(segment['aa_ref_ids'])[1:-1].tolist())
                    inner_aa_alt_ids = list(np.asarray(segment['aa_alt_ids'])[1:-1].tolist())
                    inner_event_type_ids = list(np.asarray(segment['event_type_ids'])[1:-1].tolist())
                    inner_nt_signature_ids = list(np.asarray(segment['nt_signature_ids'])[1:-1].tolist())
                    full_len = len(np.asarray(segment['input_ids']))
                    inner_af_values = list(np.asarray(segment.get('af_values', np.zeros(full_len, dtype=np.float32)))[1:-1].tolist())
                    inner_af_missing = list(np.asarray(segment.get('af_missing', np.ones(full_len, dtype=np.float32)))[1:-1].tolist())
                    inner_gene_tag_ids = list(np.asarray(segment['gene_tag_ids'])[1:-1].tolist())
                    inner_events = list(segment.get('events', []) or [])
                    inner_event_positions = list(np.asarray(segment.get('event_positions', []), dtype=np.int64).tolist())

                    for idx_token, token_id in enumerate(inner_input_ids):
                        if int(token_id) not in ALL_EVENT_TOKEN_IDS:
                            continue
                        flat_input_ids.append(int(token_id))
                        flat_attention_mask.append(1)
                        flat_position_ids.append(int(inner_position_ids[idx_token]))
                        flat_aa_ref_ids.append(int(inner_aa_ref_ids[idx_token]))
                        flat_aa_alt_ids.append(int(inner_aa_alt_ids[idx_token]))
                        flat_event_type_ids.append(int(inner_event_type_ids[idx_token]))
                        flat_nt_signature_ids.append([int(x) for x in inner_nt_signature_ids[idx_token]])
                        flat_af_values.append(float(inner_af_values[idx_token]) if idx_token < len(inner_af_values) else 0.0)
                        flat_af_missing.append(float(inner_af_missing[idx_token]) if idx_token < len(inner_af_missing) else 1.0)
                        flat_gene_tag_ids.append(int(inner_gene_tag_ids[idx_token]))
                        if idx_token < len(inner_events):
                            flat_events.append(inner_events[idx_token])
                        if idx_token < len(inner_event_positions):
                            flat_event_positions.append(int(inner_event_positions[idx_token]))
                        flat_mutation_count += 1
                        flat_gene_names.append(str(segment.get('gene_name')))

                if flat_mutation_count <= 0:
                    flat_gene_names = []
                flat_budget = max(1, max_gene_length - 2)
                if len(flat_input_ids) - 1 > flat_budget:
                    keep_n = flat_budget
                    flat_input_ids = [flat_input_ids[0]] + flat_input_ids[1:1 + keep_n] + [token_vocab['EOS']]
                    flat_attention_mask = [1] * len(flat_input_ids)
                    flat_position_ids = [flat_position_ids[0]] + flat_position_ids[1:1 + keep_n] + [SPECIAL_POSITION_ID]
                    flat_aa_ref_ids = [flat_aa_ref_ids[0]] + flat_aa_ref_ids[1:1 + keep_n] + [aa_ref_pad_id]
                    flat_aa_alt_ids = [flat_aa_alt_ids[0]] + flat_aa_alt_ids[1:1 + keep_n] + [aa_alt_pad_id]
                    flat_event_type_ids = [flat_event_type_ids[0]] + flat_event_type_ids[1:1 + keep_n] + [event_type_pad_id]
                    flat_nt_signature_ids = [flat_nt_signature_ids[0]] + flat_nt_signature_ids[1:1 + keep_n] + [[nt_signature_pad_id, nt_signature_pad_id, nt_signature_pad_id]]
                    flat_af_values = [flat_af_values[0]] + flat_af_values[1:1 + keep_n] + [0.0]
                    flat_af_missing = [flat_af_missing[0]] + flat_af_missing[1:1 + keep_n] + [1.0]
                    flat_gene_tag_ids = [flat_gene_tag_ids[0]] + flat_gene_tag_ids[1:1 + keep_n] + [0]
                    flat_events = flat_events[:keep_n]
                    flat_event_positions = flat_event_positions[:keep_n]
                    flat_gene_names = flat_gene_names[:keep_n]
                    flat_mutation_count = keep_n
                else:
                    flat_input_ids = flat_input_ids + [token_vocab['EOS']]
                    flat_attention_mask = flat_attention_mask + [1]
                    flat_position_ids = flat_position_ids + [SPECIAL_POSITION_ID]
                    flat_aa_ref_ids = flat_aa_ref_ids + [aa_ref_pad_id]
                    flat_aa_alt_ids = flat_aa_alt_ids + [aa_alt_pad_id]
                    flat_event_type_ids = flat_event_type_ids + [event_type_pad_id]
                    flat_nt_signature_ids = flat_nt_signature_ids + [[nt_signature_pad_id, nt_signature_pad_id, nt_signature_pad_id]]
                    flat_af_values = flat_af_values + [0.0]
                    flat_af_missing = flat_af_missing + [1.0]
                    flat_gene_tag_ids = flat_gene_tag_ids + [0]

                flat_gene_segments = [{
                    'gene_name': 'FLAT',
                    'input_ids': np.array(flat_input_ids, dtype=np.int64),
                    'attention_mask': np.array(flat_attention_mask, dtype=np.int64),
                    'position_ids': np.array(flat_position_ids, dtype=np.int64),
                    'aa_ref_ids': np.array(flat_aa_ref_ids, dtype=np.int64),
                    'aa_alt_ids': np.array(flat_aa_alt_ids, dtype=np.int64),
                    'event_type_ids': np.array(flat_event_type_ids, dtype=np.int64),
                    'nt_signature_ids': np.array(flat_nt_signature_ids, dtype=np.int64),
                    'af_values': np.array(flat_af_values, dtype=np.float32),
                    'af_missing': np.array(flat_af_missing, dtype=np.float32),
                    'gene_tag_ids': np.array(flat_gene_tag_ids, dtype=np.int64),
                    'events': flat_events,
                    'lof_types': sorted({
                        int(_event_lof_type_id(event))
                        for event in flat_events
                        if int(_event_lof_type_id(event)) > 0
                    }),
                    'has_lof': any(int(_event_lof_type_id(event)) > 0 for event in flat_events),
                    'event_positions': np.array(flat_event_positions, dtype=np.int64),
                    'mutation_count': flat_mutation_count,
                    'weight': 1.0,
                }]

            aux_labels = _derive_sample_aux_labels(strain_gene_segments)

            # Inject MIC data (only for samples with an MIC for this drug)
            mic_info = mic_lookup.get(strain_id, {}).get(drug_upper, {})
            mic_value = mic_info.get('mic_value')
            mic_quality = str(mic_info.get('mic_quality', '')).upper()
            mic_available = (
                mic_value is not None
                and np.isfinite(mic_value)
                and mic_value > 0.0
                and mic_quality == 'HIGH'
            )
            mic_log2 = float(np.log2(mic_value)) if mic_available else float('nan')

            # Binary label (for stratification/logging); I samples are excluded from the main task.
            label_float = float(label)
            label_bin = int(label_float) if label_float in (0.0, 1.0) else -1

            # Gene disruption score: maximum disruption score across all genes
            strain_disruption = 0.0
            for seg in strain_gene_segments:
                seg_score = float(seg.get('gene_disruption_score', 0.0))
                if seg_score > strain_disruption:
                    strain_disruption = seg_score

            all_strains_data.append({
                'strain_id': strain_id,
                'gene_segments': strain_gene_segments,
                'flat_gene_segments': flat_gene_segments if flatten_to_single_sequence else strain_gene_segments,
                'label': label,
                'label_bin': label_bin,
                'lineage': lineage_value,
                'lineage_id': lineage_value,  # also stored as lineage_id for use by the Dataset
                'patric': patric_value,
                'lof_label': int(aux_labels['lof_label']),
                'gene_disruption_label': int(aux_labels['gene_disruption_label']),
                'pattern_type_label': int(aux_labels['pattern_type_label']),
                'gene_disruption_score': float(strain_disruption),
                'mic_available': mic_available,
                'mic_log2': float(mic_log2),
                'mic_value': float(mic_value) if mic_available else float('nan'),
            })

            if max_samples is not None and max_samples > 0 and len(all_strains_data) >= max_samples:
                break

    return all_strains_data

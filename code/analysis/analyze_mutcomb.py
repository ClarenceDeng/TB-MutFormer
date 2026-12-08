#!/usr/bin/env python3
"""Extract mutation interactions from trained DR experiments.

This script computes a compact mutation-combination interaction table from
`analyze.py`-style processed data.

Interaction definition used here:
  Let P0 be the original predicted resistant probability of a strain.
  Let P1 and P2 be the probabilities after ablating mutation 1 or mutation 2.
  Let P12 be the probability after ablating both mutations together.

  Single importance:
    I1 = P0 - P1
    I2 = P0 - P2

  Pair importance:
    I12 = P0 - P12

  Interaction residual:
    J12 = I12 - I1 - I2
        = P1 + P2 - P12 - P0

Positive J12 means the pair effect is stronger than the additive sum of the two
single-mutation effects on the resistant probability scale.

To keep compute small, the script uses a two-stage screening strategy:
    1. computes all single-mutation ablations for each strain;
    2. screens strains by high resistant prediction, resistant ground truth,
         and lack of any strong single mutation;
    3. computes all pairwise double ablations only for the screened strains.

An optional legacy mode can still limit pair candidates to top-K mutations,
but the default is strain-level screening + full pairwise evaluation within
the screened strains.

Outputs:
  <experiment_dir>/analysis_mutcomb/<drug>/<dataset>_<split>/
    - mutation_single_per_strain.csv
    - mutation_single.csv
    - mutation_pair_per_strain.csv
    - mutation_pair.csv
    - mutcomb_manifest.json

The script assumes flat-sequence processed samples, which is the current
analysis pipeline used by this project.
"""

from __future__ import annotations

import argparse
import copy
import json
import os
import re
import sys
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd
import torch

_PACKAGE_ROOT = Path(__file__).resolve().parents[2]
for _code_subdir in (_PACKAGE_ROOT / "code" / "tbmutformer", _PACKAGE_ROOT / "code" / "analysis"):
    if str(_code_subdir) not in sys.path:
        sys.path.insert(0, str(_code_subdir))

from analyze import (  # noqa: E402
    _build_gene_tag_vocab,
    _find_analysis_data_path,
    _find_model_path,
    _get_effective_segments,
    _infer_use_flat_sequence,
    _list_predictable_drugs,
    _load_analysis_payload,
    _load_model,
    _load_model_config,
    _normalize_text,
    _predict_probabilities,
    _prepare_variant_sample,
    _resolve_precise_site_label,
    _resolve_split_filter,
    _sanitize_site_label,
)
from annotation_utils import local_hgvs_label_for_event, resolve_display_gene_for_event  # noqa: E402
from config import read_phenotype_csv, resolve_device, slugify  # noqa: E402
from data import load_processed_feature_vocabs, resolve_drug_abbreviations  # noqa: E402


DEFAULT_DATA_ROOT = _PACKAGE_ROOT / "data"
DATASET_TAGS: Tuple[str, ...] = ("final", "sz")


def _normalize_status(value: Any) -> str:
    text = _normalize_text(value).upper()
    if text in {"S", "R"}:
        return text
    return ""


def _safe_int(value: Any, default: int = 0) -> int:
    try:
        if value is None:
            return int(default)
        numeric = pd.to_numeric(value, errors="coerce")
        if pd.isna(numeric):
            return int(default)
        return int(numeric)
    except Exception:
        return int(default)


def _is_standard_mutation_format(*, site_label: str, mutation_label: str) -> bool:
    s = _normalize_text(site_label)
    m = _normalize_text(mutation_label)
    if not s and not m:
        return False
    merged = " | ".join([x for x in [s, m] if x])
    if not re.search(r"(^|[:\s])(p\.|c\.|n\.)", merged):
        return False
    site_has_hgvs_anchor = bool(re.search(r"(^|[:\s])(p\.|c\.|n\.)", s))
    if not site_has_hgvs_anchor:
        raw_token = _normalize_text(m) if m else _normalize_text(s.split(":")[-1])
        if re.fullmatch(r"[ACGT]\d+[ACGT]", raw_token):
            return False
    if re.fullmatch(r"site\d+", _normalize_text(s), flags=re.IGNORECASE):
        return False
    return True


def _load_drug_label_map(label_file: Path, drug_column: str) -> Dict[str, str]:
    df = read_phenotype_csv(str(label_file))
    if "Run" not in df.columns:
        raise ValueError(f"Label file is missing the Run column: {label_file}")
    if drug_column not in df.columns:
        raise ValueError(f"Label file is missing drug column {drug_column}: {label_file}")
    runs = df["Run"].astype(str).str.strip()
    statuses = df[drug_column].map(_normalize_status)
    label_map = {
        str(run): status
        for run, status in zip(runs, statuses, strict=False)
        if str(run).strip() and status in {"S", "R"}
    }
    return label_map


def _bootstrap_mean_ci(
    values: Sequence[float],
    *,
    alpha: float = 0.95,
    n_bootstrap: int = 1000,
    seed: int = 42,
) -> Tuple[float, float]:
    arr = np.asarray(list(values), dtype=float)
    arr = arr[np.isfinite(arr)]
    if arr.size == 0:
        return float("nan"), float("nan")
    if arr.size == 1:
        return float(arr[0]), float(arr[0])
    rng = np.random.default_rng(int(seed))
    n_boot = max(1, int(n_bootstrap))
    sample_means = np.empty(n_boot, dtype=float)
    for i in range(n_boot):
        idx = rng.integers(0, arr.size, size=arr.size)
        sample_means[i] = float(np.mean(arr[idx]))
    low_q = (1.0 - float(alpha)) / 2.0
    high_q = 1.0 - low_q
    return float(np.quantile(sample_means, low_q)), float(np.quantile(sample_means, high_q))


def _build_event_descriptor(
    *,
    sample: Dict[str, Any],
    seg: Dict[str, Any],
    event: Dict[str, Any],
    event_index: int,
    gene_name_by_tag: Dict[int, str],
    gene_tag_id: int,
) -> Dict[str, Any]:
    genegrid_name = gene_name_by_tag.get(gene_tag_id, _normalize_text(seg.get("gene_name")))
    gene_name = resolve_display_gene_for_event(
        genegrid_name=genegrid_name,
        event=event,
        fallback_gene=genegrid_name,
    )
    site_position = int(event.get("site_index_1based") or event.get("event_anchor_value") or (event_index + 1))
    event_type = _normalize_text(event.get("event_type"))
    mutation_label = _normalize_text(
        event.get("mutation_type_label")
        or event.get("nt_signature_token")
        or event_type
    )
    site_label = _sanitize_site_label(
        event.get("aa_site_label") or event.get("site_label") or f"site{site_position}",
        gene_name=gene_name,
    )
    site_label = _resolve_precise_site_label(
        event=event,
        gene_name=gene_name,
        site_label=site_label,
        mutation_label=mutation_label,
    )
    local_site_label = local_hgvs_label_for_event(
        gene_name=gene_name,
        event=event,
        mutation_label=mutation_label,
        fallback_site_label=site_label,
    )
    if local_site_label:
        site_label = _sanitize_site_label(local_site_label, gene_name=gene_name)

    nt_sig = _normalize_text(event.get("nt_signature_token") or event.get("nt_signature") or "")
    is_syn = bool(event.get("is_synonymous", False)) or ("p.Syn" in (site_label or "")) or (mutation_label == "p.Syn")
    if is_syn and nt_sig:
        if not ("p." in site_label or "c." in site_label or "n." in site_label):
            return {}

    if not _is_standard_mutation_format(site_label=site_label, mutation_label=mutation_label):
        return {}

    event_key = f"{gene_name}||{site_label or site_position}||{mutation_label or event_type}||{site_position}"
    return {
        "drug": sample.get("drug", ""),
        "dataset": sample.get("dataset", ""),
        "strain_id": str(sample.get("strain_id")),
        "gene_name": gene_name,
        "genegrid_name": genegrid_name,
        "gene_tag_id": int(gene_tag_id),
        "site_position": int(site_position),
        "mutation_label": mutation_label,
        "event_type": event_type,
        "site_label": site_label,
        "event_index": int(event_index),
        "event_key": event_key,
        "is_synonymous": bool(event.get("is_synonymous", False)),
        "is_coding_region": int(event.get("in_coding_region", 0)),
    }


def _single_summary(df: pd.DataFrame, *, alpha: float, n_bootstrap: int, seed: int) -> pd.DataFrame:
    if df is None or df.empty:
        return pd.DataFrame()

    rows: List[Dict[str, Any]] = []
    group_cols = [
        "drug",
        "dataset",
        "gene_name",
        "site_position",
        "mutation_label",
        "site_label",
        "event_key",
    ]
    for keys, group in df.groupby(group_cols, dropna=False):
        if not isinstance(keys, tuple):
            keys = (keys,)
        row = {col: val for col, val in zip(group_cols, keys)}
        values = pd.to_numeric(group["single_importance_signed"], errors="coerce").dropna().to_numpy(dtype=float)
        row["count"] = int(values.size)
        row["mean_single_importance_signed"] = float(np.mean(values)) if values.size else float("nan")
        row["median_single_importance_signed"] = float(np.median(values)) if values.size else float("nan")
        row["std_single_importance_signed"] = float(np.std(values, ddof=1)) if values.size > 1 else float("nan")
        row["mean_abs_single_importance"] = float(np.mean(np.abs(values))) if values.size else float("nan")
        low, high = _bootstrap_mean_ci(values, alpha=alpha, n_bootstrap=n_bootstrap, seed=seed)
        row["ci_low"] = low
        row["ci_high"] = high
        row["ci_cross_zero"] = bool(np.isfinite(low) and np.isfinite(high) and low <= 0.0 <= high)
        rows.append(row)

    out = pd.DataFrame(rows)
    if not out.empty:
        out = out.sort_values(["mean_abs_single_importance", "count"], ascending=[False, False]).reset_index(drop=True)
    return out


def _pair_summary(df: pd.DataFrame, *, alpha: float, n_bootstrap: int, seed: int) -> pd.DataFrame:
    if df is None or df.empty:
        return pd.DataFrame()

    rows: List[Dict[str, Any]] = []
    group_cols = [
        "drug",
        "dataset",
        "pair_label",
        "gene_name_1",
        "site_position_1",
        "mutation_label_1",
        "site_label_1",
        "gene_name_2",
        "site_position_2",
        "mutation_label_2",
        "site_label_2",
    ]
    for keys, group in df.groupby(group_cols, dropna=False):
        if not isinstance(keys, tuple):
            keys = (keys,)
        row = {col: val for col, val in zip(group_cols, keys)}
        interaction_values = pd.to_numeric(group["interaction_signed"], errors="coerce").dropna().to_numpy(dtype=float)
        pair_importance_values = pd.to_numeric(group["pair_importance_signed"], errors="coerce").dropna().to_numpy(dtype=float)
        single_1_values = pd.to_numeric(group["single_importance_1"], errors="coerce").dropna().to_numpy(dtype=float)
        single_2_values = pd.to_numeric(group["single_importance_2"], errors="coerce").dropna().to_numpy(dtype=float)
        row["count"] = int(interaction_values.size)
        row["mean_single_importance_1_signed"] = float(np.mean(single_1_values)) if single_1_values.size else float("nan")
        row["mean_abs_single_importance_1"] = float(np.mean(np.abs(single_1_values))) if single_1_values.size else float("nan")
        row["mean_single_importance_2_signed"] = float(np.mean(single_2_values)) if single_2_values.size else float("nan")
        row["mean_abs_single_importance_2"] = float(np.mean(np.abs(single_2_values))) if single_2_values.size else float("nan")
        row["mean_pair_importance_signed"] = float(np.mean(pair_importance_values)) if pair_importance_values.size else float("nan")
        row["mean_interaction_signed"] = float(np.mean(interaction_values)) if interaction_values.size else float("nan")
        row["median_interaction_signed"] = float(np.median(interaction_values)) if interaction_values.size else float("nan")
        row["std_interaction_signed"] = float(np.std(interaction_values, ddof=1)) if interaction_values.size > 1 else float("nan")
        row["mean_abs_interaction"] = float(np.mean(np.abs(interaction_values))) if interaction_values.size else float("nan")
        low, high = _bootstrap_mean_ci(interaction_values, alpha=alpha, n_bootstrap=n_bootstrap, seed=seed)
        row["ci_low"] = low
        row["ci_high"] = high
        row["ci_cross_zero"] = bool(np.isfinite(low) and np.isfinite(high) and low <= 0.0 <= high)
        rows.append(row)

    out = pd.DataFrame(rows)
    if not out.empty:
        out = out.sort_values(["mean_abs_interaction", "count"], ascending=[False, False]).reset_index(drop=True)
    return out


PAIR_PER_STRAIN_COLUMNS: List[str] = [
    "drug",
    "dataset",
    "split",
    "strain_id",
    "cohort",
    "cohort_role",
    "base_prob",
    "single_prob_1",
    "single_prob_2",
    "pair_prob",
    "single_importance_1",
    "single_importance_2",
    "pair_importance_signed",
    "interaction_signed",
    "interaction_abs",
    "pair_label",
    "gene_name_1",
    "site_position_1",
    "mutation_label_1",
    "site_label_1",
    "gene_name_2",
    "site_position_2",
    "mutation_label_2",
    "site_label_2",
    "candidate_rank_1",
    "candidate_rank_2",
    "screen_pass",
    "true_label",
    "max_single_abs_importance",
    "selection_mode",
]

PAIR_SUMMARY_COLUMNS: List[str] = [
    "drug",
    "dataset",
    "pair_label",
    "gene_name_1",
    "site_position_1",
    "mutation_label_1",
    "site_label_1",
    "gene_name_2",
    "site_position_2",
    "mutation_label_2",
    "site_label_2",
    "count",
    "mean_single_importance_1_signed",
    "mean_abs_single_importance_1",
    "mean_single_importance_2_signed",
    "mean_abs_single_importance_2",
    "mean_pair_importance_signed",
    "mean_interaction_signed",
    "median_interaction_signed",
    "std_interaction_signed",
    "mean_abs_interaction",
    "ci_low",
    "ci_high",
    "ci_cross_zero",
]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Extract mutation interaction tables from trained DR experiments")
    parser.add_argument("--experiment_dir", type=str, required=True, help="Experiment directory; must contain model_weights/ and analysis_data/")
    parser.add_argument("--data_root", type=str, default=str(DEFAULT_DATA_ROOT), help="Data root directory used to resolve the all-drug list")
    parser.add_argument("--labels_csv", type=str, default="", help="Explicit label CSV (optional; defaults to <data_root>/<dataset>_result.csv)")
    parser.add_argument("--dataset", type=str, choices=list(DATASET_TAGS), default="final")
    parser.add_argument("--drug", type=str, default="all", help="Drug abbreviation, or all for batch analysis")
    parser.add_argument("--split", type=str, choices=["all", "train", "val", "test"], default="all")
    parser.add_argument("--model_path", type=str, default="", help="Explicit checkpoint path (optional)")
    parser.add_argument("--analysis_data_path", type=str, default="", help="Explicit analysis_data path (optional)")
    parser.add_argument("--batch_size", type=int, default=64, help="Inference batch size")
    parser.add_argument("--use_gpu", type=int, nargs="?", const=0, default=0, help="GPU index to use; pass a negative value to force CPU")
    parser.add_argument("--max_strains", type=int, default=0, help="Maximum number of strains to analyze; 0 means all")
    parser.add_argument(
        "--selection_mode",
        type=str,
        choices=["screened_all"],
        default="screened_all",
        help="screened_all: first screen strains, then evaluate all within-strain mutation pairs",
    )
    parser.add_argument("--screen_base_prob_threshold", type=float, default=0.7, help="Strain-screening threshold: lower bound on the original predicted resistance probability")
    parser.add_argument("--screen_max_single_importance", type=float, default=0.2, help="Strain-screening threshold: upper bound on the maximum absolute single-mutation importance")
    # legacy top-K mode removed
    parser.add_argument("--bootstrap_iters", type=int, default=1000, help="Number of bootstrap iterations used for the 95%% CI")
    parser.add_argument("--bootstrap_alpha", type=float, default=0.95, help="CI coverage level")
    parser.add_argument("--seed", type=int, default=42, help="Random seed")
    parser.add_argument("--output_dir", type=str, default="", help="Explicit output directory (optional)")
    parser.add_argument("--mutation_single_path", type=str, default="", help="Explicit path to mutation_importance_per_strain.csv (for joint analysis)")
    parser.add_argument("--mutation_mean_path", type=str, default="", help="Explicit path to mutation_importance.csv (for joint analysis)")
    return parser.parse_args()


def _prepare_output_dir(experiment_dir: Path, drug: str, dataset: str, split: str, explicit_output_dir: str) -> Path:
    if explicit_output_dir:
        return Path(explicit_output_dir).expanduser().resolve()
    return experiment_dir / "analysis_mutcomb" / slugify(drug) / f"{dataset}_{split}"


def _find_mutation_single_path(experiment_dir: Path, drug: str, dataset: str, split: str, explicit_path: str) -> Path:
    if explicit_path:
        p = Path(explicit_path).expanduser().resolve()
        if not p.is_file():
            raise FileNotFoundError(f"mutation_importance_per_strain file does not exist: {p}")
        return p

    candidate = experiment_dir / "analysis" / slugify(drug) / f"{dataset}_{split}" / "mutation_importance_per_strain.csv"
    if candidate.is_file():
        return candidate

    raise FileNotFoundError(
        f"mutation_importance_per_strain.csv not found: {candidate}; please run scripts/analyze.py first to generate single-mutation results"
    )


def _find_mutation_mean_path(experiment_dir: Path, drug: str, dataset: str, split: str, explicit_path: str = "") -> Path:
    if explicit_path:
        p = Path(explicit_path).expanduser().resolve()
        if not p.is_file():
            raise FileNotFoundError(f"mutation_importance file does not exist: {p}")
        return p
    candidate_split = experiment_dir / "analysis" / slugify(drug) / f"{dataset}_{split}" / "mutation_importance.csv"
    if not candidate_split.is_file():
        raise FileNotFoundError(f"mutation_importance.csv not found: {candidate_split}")
    return candidate_split


def _build_event_key(gene_name: Any, site_label: Any, mutation_label: Any) -> str:
    return f"{_normalize_text(gene_name)}||{_normalize_text(site_label)}||{_normalize_text(mutation_label)}"


def _load_mutation_mean_abs_map(mean_path: Path) -> Dict[str, float]:
    df = pd.read_csv(mean_path, low_memory=False)
    if df.empty:
        raise ValueError(f"Mean single-mutation file is empty: {mean_path}")

    work = df.copy()
    if "event_key" not in work.columns:
        needed = {"gene_name", "site_label", "mutation_label"}
        if not needed.issubset(set(work.columns)):
            raise ValueError(f"mutation_importance.csv is missing event_key or required columns {sorted(needed)}: {mean_path}")
        work["event_key"] = work.apply(
            lambda row: _build_event_key(row.get("gene_name"), row.get("site_label"), row.get("mutation_label")),
            axis=1,
        )

    if "mean_abs_importance" in work.columns:
        work["mean_abs_importance"] = pd.to_numeric(work["mean_abs_importance"], errors="coerce")
    elif "mean_signed_importance" in work.columns:
        work["mean_abs_importance"] = pd.to_numeric(work["mean_signed_importance"], errors="coerce").abs()
    else:
        raise ValueError(f"mutation_importance.csv is missing mean_abs_importance or mean_signed_importance: {mean_path}")

    out: Dict[str, float] = {}
    for row in work.itertuples(index=False):
        key = str(getattr(row, "event_key"))
        value = float(getattr(row, "mean_abs_importance")) if pd.notna(getattr(row, "mean_abs_importance")) else float("nan")
        if key and np.isfinite(value):
            out[key] = value
    return out


def _load_single_table(single_path: Path) -> pd.DataFrame:
    df = pd.read_csv(single_path, low_memory=False)
    if df.empty:
        raise ValueError(f"Single-mutation file is empty: {single_path}")
    df = df.copy()
    if "single_importance_signed" not in df.columns:
        if "importance_signed" in df.columns:
            df["single_importance_signed"] = pd.to_numeric(df["importance_signed"], errors="coerce")
        else:
            raise ValueError(f"mutation_importance_per_strain.csv is missing single-mutation importance columns: {single_path}")
    if "event_key" not in df.columns:
        if "mutation_key" in df.columns:
            df["event_key"] = df["mutation_key"].astype(str)
        else:
            df["event_key"] = df.apply(
                lambda row: f"{_normalize_text(row.get('gene_name'))}||{_normalize_text(row.get('site_label') or row.get('mutation_label'))}||{_safe_int(row.get('event_index'))}",
                axis=1,
            )
    if "event_index" not in df.columns:
        df["event_index"] = pd.to_numeric(df.get("site_position"), errors="coerce").fillna(0).astype(int)
    else:
        df["event_index"] = pd.to_numeric(df["event_index"], errors="coerce").fillna(0).astype(int)
    required = {"strain_id", "base_prob", "single_importance_signed", "event_key", "event_index"}
    missing = required - set(df.columns)
    if missing:
        raise ValueError(f"mutation_importance_per_strain.csv is missing required columns {sorted(missing)}: {single_path}")

    # Drop non-standard fallback mutation labels (e.g., C2A / site123) to keep
    # downstream tables strictly HGVS-like.
    if {"site_label", "mutation_label"}.issubset(set(df.columns)):
        keep_mask = df.apply(
            lambda r: _is_standard_mutation_format(
                site_label=r.get("site_label"),
                mutation_label=r.get("mutation_label"),
            ),
            axis=1,
        )
        before = len(df)
        df = df[keep_mask].copy()
        dropped = before - len(df)
        if dropped > 0:
            print(f"[filter] dropped non-standard mutation labels: {dropped}")

    return df.copy()


def _build_strain_screen_table(
    single_df: pd.DataFrame,
    *,
    drug: str,
    dataset: str,
    split: str,
    drug_label_map: Dict[str, str],
    mutation_mean_abs_map: Dict[str, float],
    screen_base_prob_threshold: float,
    screen_max_single_importance: float,
) -> pd.DataFrame:
    rows: List[Dict[str, Any]] = []
    for strain_id, group in single_df.groupby("strain_id", dropna=False):
        group = group.copy()
        base_prob = float(pd.to_numeric(group["base_prob"], errors="coerce").dropna().iloc[0])
        single_values = pd.to_numeric(group["single_importance_signed"], errors="coerce").dropna().to_numpy(dtype=float)
        max_single_abs_importance_per_strain = float(np.max(np.abs(single_values))) if single_values.size else float("nan")
        mean_abs_values = [
            float(mutation_mean_abs_map.get(str(event_key), float("nan")))
            for event_key in group["event_key"].astype(str).tolist()
        ]
        finite_mean_abs_values = [value for value in mean_abs_values if np.isfinite(value)]
        max_single_abs_importance = float(np.max(finite_mean_abs_values)) if finite_mean_abs_values else float("nan")
        true_label = _normalize_status(drug_label_map.get(str(strain_id), ""))
        screen_pass = bool(
            true_label == "R"
            and base_prob >= float(screen_base_prob_threshold)
            and np.isfinite(max_single_abs_importance)
            and max_single_abs_importance < float(screen_max_single_importance)
        )
        cohort = str(group["cohort"].iloc[0]) if "cohort" in group.columns else "development"
        cohort_role = str(group["cohort_role"].iloc[0]) if "cohort_role" in group.columns else "model_development"
        rows.append(
            {
                "drug": drug,
                "dataset": dataset,
                "split": split,
                "strain_id": str(strain_id),
                "cohort": cohort,
                "cohort_role": cohort_role,
                "base_prob": float(base_prob),
                "true_label": true_label,
                "max_single_abs_importance": max_single_abs_importance,
                "max_single_abs_importance_per_strain": max_single_abs_importance_per_strain,
                "screen_base_prob_threshold": float(screen_base_prob_threshold),
                "screen_max_single_importance": float(screen_max_single_importance),
                "screen_pass": bool(screen_pass),
                "n_events": int(len(group)),
            }
        )
    return pd.DataFrame(rows)


def _mutcomb_for_drug(
    *,
    experiment_dir: Path,
    dataset: str,
    drug: str,
    split: str,
    model_path: Path,
    analysis_data_path: Path,
    output_dir: Path,
    device: torch.device,
    batch_size: int,
    max_strains: int,
    selection_mode: str,
    drug_label_map: Dict[str, str],
    screen_base_prob_threshold: float,
    screen_max_single_importance: float,
    bootstrap_iters: int,
    bootstrap_alpha: float,
    seed: int,
    mutation_single_path: Optional[Path] = None,
    mutation_mean_path: Optional[Path] = None,
) -> Dict[str, Any]:
    analysis_data = _load_analysis_payload(analysis_data_path)
    model_config = _load_model_config(experiment_dir)

    strains = list(analysis_data.get("all_strains_data", []) or [])
    if not strains:
        raise ValueError(f"analysis_data does not contain all_strains_data: {analysis_data_path}")

    split_by_strain = {str(k): str(v).strip().lower() for k, v in (analysis_data.get("split_by_strain", {}) or {}).items()}
    selected_strains = _resolve_split_filter(strains, split_by_strain, split)
    if int(max_strains) > 0:
        selected_strains = list(selected_strains[: int(max_strains)])
    if not selected_strains:
        raise ValueError(f"No samples remain after split={split}; please check split_by_strain in analysis_data")

    strain_lookup = {str(sample.get("strain_id")): sample for sample in selected_strains}

    single_path = _find_mutation_single_path(experiment_dir, drug, dataset, split, str(mutation_single_path) if mutation_single_path else "")
    mutation_mean_path = _find_mutation_mean_path(experiment_dir, drug, dataset, split, str(mutation_mean_path) if mutation_mean_path else "")
    single_df = _load_single_table(single_path)
    mutation_mean_abs_map = _load_mutation_mean_abs_map(mutation_mean_path)
    single_df = single_df[single_df["strain_id"].astype(str).isin(strain_lookup.keys())].copy()
    if single_df.empty:
        raise ValueError(f"mutation_importance_per_strain.csv is empty after filtering: {single_path}")

    if "event_pos" not in single_df.columns:
        single_df["event_pos"] = pd.to_numeric(single_df.get("event_index"), errors="coerce").fillna(0).astype(int) + 1

    strain_df = _build_strain_screen_table(
        single_df,
        drug=drug,
        dataset=dataset,
        split=split,
        drug_label_map=drug_label_map,
        mutation_mean_abs_map=mutation_mean_abs_map,
        screen_base_prob_threshold=screen_base_prob_threshold,
        screen_max_single_importance=screen_max_single_importance,
    )

    print(f"[load] Single-mutation file: {single_path}")
    print(f"[load] Mean single-mutation file: {mutation_mean_path}")
    print(f"[load] analysis_data: {analysis_data_path}")
    print(f"[info] Selected samples: {len(selected_strains)} / {len(strains)} (split={split})")
    print(f"[info] selection_mode={selection_mode}")
    print(f"[info] screen_base_prob_threshold={screen_base_prob_threshold}, screen_max_single_importance={screen_max_single_importance}")
    print("[info] screening_single_importance_source=global_mean_abs")

    single_summary = _single_summary(single_df, alpha=bootstrap_alpha, n_bootstrap=bootstrap_iters, seed=seed)

    pair_rows: List[Dict[str, Any]] = []
    need_pair_model = bool(strain_df["screen_pass"].sum())
    if need_pair_model:
        feature_vocabs = {
            "aa_ref_vocab": analysis_data.get("feature_vocabs", {}).get("aa_ref_vocab", {}),
            "aa_alt_vocab": analysis_data.get("feature_vocabs", {}).get("aa_alt_vocab", {}),
            "event_type_vocab": analysis_data.get("feature_vocabs", {}).get("event_type_vocab", {}),
            "nt_signature_vocab": analysis_data.get("feature_vocabs", {}).get("nt_signature_vocab", {}),
        }
        if not feature_vocabs["aa_ref_vocab"]:
            processed_root = analysis_data.get("processed_input_root")
            if processed_root:
                root = Path(str(processed_root)).expanduser()
                loaded = load_processed_feature_vocabs(root)
                feature_vocabs = {
                    "aa_ref_vocab": loaded["aa_ref_vocab"],
                    "aa_alt_vocab": loaded["aa_alt_vocab"],
                    "event_type_vocab": loaded["event_type_vocab"],
                    "nt_signature_vocab": loaded["nt_signature_vocab"],
                    "aa_ref_pad_id": loaded["aa_ref_pad_id"],
                    "aa_alt_pad_id": loaded["aa_alt_pad_id"],
                    "event_type_pad_id": loaded["event_type_pad_id"],
                    "nt_signature_pad_id": loaded["nt_signature_pad_id"],
                    "token_vocab": loaded["token_vocab"],
                    "token_vocab_size": loaded["token_vocab_size"],
                    "aa_ref_vocab_size": loaded["aa_ref_vocab_size"],
                    "aa_alt_vocab_size": loaded["aa_alt_vocab_size"],
                    "event_type_vocab_size": loaded["event_type_vocab_size"],
                    "nt_signature_vocab_size": loaded["nt_signature_vocab_size"],
                }

        model = _load_model(
            model_path=model_path,
            feature_vocabs=feature_vocabs,
            model_config=model_config,
            device=device,
        )

        print(f"[load] Model file: {model_path}")

        pair_strain_ids = strain_df.loc[strain_df["screen_pass"]].get("strain_id", pd.Series(dtype=str)).astype(str).tolist()
        pair_strain_ids = [sid for sid in pair_strain_ids if sid in strain_lookup]
        # Keep a set for fast membership checks and counters for unexpected cases.
        pair_strain_ids_set = set(pair_strain_ids)
        pair_generated = 0
        pair_skipped_unscreened = 0
        pair_events_dropped_by_single_guard = 0
        pair_strains_empty_after_single_guard = 0

        for strain_id in pair_strain_ids:
            sample = copy.deepcopy(strain_lookup[strain_id])
            sample["drug"] = drug
            sample["dataset"] = dataset

            group = single_df[single_df["strain_id"].astype(str) == strain_id].copy()
            group = group.sort_values(["event_index", "site_position", "event_pos"], ascending=[True, True, True]).reset_index(drop=True)
            if group.empty:
                continue

            base_prob = float(pd.to_numeric(group["base_prob"], errors="coerce").dropna().iloc[0])
            single_importances = pd.to_numeric(group["single_importance_signed"], errors="coerce").fillna(0.0).to_numpy(dtype=float)

            # Defensive event-level guard: even inside a screened strain, only
            # allow events whose absolute single importance is strictly below
            # the screening threshold.
            candidate_order = []
            for idx in range(len(group)):
                event_key = str(group.iloc[idx].get("event_key", ""))
                mean_abs_importance = float(mutation_mean_abs_map.get(event_key, float("nan")))
                if np.isfinite(mean_abs_importance) and mean_abs_importance < float(screen_max_single_importance):
                    candidate_order.append(idx)
            pair_events_dropped_by_single_guard += int(len(group) - len(candidate_order))
            if len(candidate_order) < 2:
                pair_strains_empty_after_single_guard += 1
                continue

            pair_samples: List[Dict[str, Any]] = []
            pair_meta: List[Tuple[int, int]] = []
            for i in range(len(candidate_order)):
                for j in range(i + 1, len(candidate_order)):
                    idx1 = int(candidate_order[i])
                    idx2 = int(candidate_order[j])
                    pos1 = int(pd.to_numeric(group.iloc[idx1].get("event_pos"), errors="coerce"))
                    pos2 = int(pd.to_numeric(group.iloc[idx2].get("event_pos"), errors="coerce"))
                    pair_samples.append(
                        _prepare_variant_sample(
                            sample,
                            use_flat_sequence=True,
                            mutate_flat_segment=(0, sorted([pos1, pos2])),
                            pad_token_id=0,
                        )
                    )
                    pair_meta.append((idx1, idx2))

            pair_probs = _predict_probabilities(
                model,
                pair_samples,
                use_flat_sequence=True,
                device=device,
                batch_size=batch_size,
            )

            for (idx1, idx2), pair_prob in zip(pair_meta, pair_probs, strict=False):
                row1 = group.iloc[idx1]
                row2 = group.iloc[idx2]
                # Strict guard: ensure the strain we are about to record actually
                # belongs to the screened set. This should always be true because
                # we iterate `for strain_id in pair_strain_ids` above, but add
                # this defensive check to catch any upstream logic regressions.
                if strain_id not in pair_strain_ids_set:
                    pair_skipped_unscreened += 1
                    if pair_skipped_unscreened <= 5:
                        print(f"[warn] skipped pair for unscreened strain {strain_id}")
                    continue
                if str(row1["event_key"]) <= str(row2["event_key"]):
                    left, right = row1, row2
                    left_imp, right_imp = float(single_importances[idx1]), float(single_importances[idx2])
                else:
                    left, right = row2, row1
                    left_imp, right_imp = float(single_importances[idx2]), float(single_importances[idx1])

                left_site_label = _normalize_text(left.get("site_label")) or f"{_normalize_text(left.get('gene_name'))}:{_safe_int(left.get('site_position'))}"
                right_site_label = _normalize_text(right.get("site_label")) or f"{_normalize_text(right.get('gene_name'))}:{_safe_int(right.get('site_position'))}"

                pair_importance = float(base_prob - float(pair_prob))
                interaction_signed = float(pair_importance - left_imp - right_imp)

                _strain_cohort = str(strain_df.loc[strain_df["strain_id"].astype(str) == strain_id, "cohort"].iloc[0]) if (not strain_df.empty and "cohort" in strain_df.columns) else "development"
                _strain_cohort_role = str(strain_df.loc[strain_df["strain_id"].astype(str) == strain_id, "cohort_role"].iloc[0]) if (not strain_df.empty and "cohort_role" in strain_df.columns) else "model_development"
                pair_rows.append(
                    {
                        "drug": drug,
                        "dataset": dataset,
                        "split": split,
                        "strain_id": strain_id,
                        "cohort": _strain_cohort,
                        "cohort_role": _strain_cohort_role,
                        "base_prob": float(base_prob),
                        "single_prob_1": float(base_prob - left_imp),
                        "single_prob_2": float(base_prob - right_imp),
                        "pair_prob": float(pair_prob),
                        "single_importance_1": left_imp,
                        "single_importance_2": right_imp,
                        "pair_importance_signed": pair_importance,
                        "interaction_signed": interaction_signed,
                        "interaction_abs": float(abs(interaction_signed)),
                        "pair_label": f"{left_site_label}+{right_site_label}",
                        "gene_name_1": left["gene_name"],
                        "site_position_1": int(left["site_position"]),
                        "mutation_label_1": left["mutation_label"],
                        "site_label_1": left_site_label,
                        "gene_name_2": right["gene_name"],
                        "site_position_2": int(right["site_position"]),
                        "mutation_label_2": right["mutation_label"],
                        "site_label_2": right_site_label,
                        "candidate_rank_1": int(idx1 + 1),
                        "candidate_rank_2": int(idx2 + 1),
                        "screen_pass": bool(strain_df.loc[strain_df["strain_id"].astype(str) == strain_id, "screen_pass"].iloc[0]) if not strain_df.empty else False,
                        "true_label": str(strain_df.loc[strain_df["strain_id"].astype(str) == strain_id, "true_label"].iloc[0]) if not strain_df.empty else "",
                        "max_single_abs_importance": float(strain_df.loc[strain_df["strain_id"].astype(str) == strain_id, "max_single_abs_importance"].iloc[0]) if not strain_df.empty else float("nan"),
                        "selection_mode": selection_mode,
                    }
                )
                pair_generated += 1

    pair_df = pd.DataFrame(pair_rows)
    pair_df = pair_df.reindex(columns=PAIR_PER_STRAIN_COLUMNS)
    pair_summary = _pair_summary(pair_df, alpha=bootstrap_alpha, n_bootstrap=bootstrap_iters, seed=seed)
    pair_summary = pair_summary.reindex(columns=PAIR_SUMMARY_COLUMNS)

    output_dir.mkdir(parents=True, exist_ok=True)
    if not single_df.empty:
        single_df.to_csv(output_dir / "mutation_single_per_strain.csv", index=False)
    if not single_summary.empty:
        single_summary.to_csv(output_dir / "mutation_single.csv", index=False)
    pair_df.to_csv(output_dir / "mutation_pair_per_strain.csv", index=False)
    pair_summary.to_csv(output_dir / "mutation_pair.csv", index=False)
    if not strain_df.empty:
        strain_df.to_csv(output_dir / "strain_screening.csv", index=False)

    manifest = {
        "timestamp": datetime.now().isoformat(timespec="seconds"),
        "drug": drug,
        "dataset": dataset,
        "split": split,
        "experiment_dir": str(experiment_dir),
        "model_path": str(model_path),
        "analysis_data_path": str(analysis_data_path),
        "single_path": str(single_path),
        "mutation_mean_path": str(mutation_mean_path),
        "screening_single_importance_source": "global_mean_abs",
        "n_strains_total": int(len(strains)),
        "n_strains_selected": int(len(selected_strains)),
        "n_single_rows": int(len(single_df)),
        "n_pair_rows": int(len(pair_df)),
        "n_pair_rows_generated": int(pair_generated) if 'pair_generated' in locals() else int(len(pair_df)),
        "n_pair_rows_skipped_unscreened": int(pair_skipped_unscreened) if 'pair_skipped_unscreened' in locals() else 0,
        "n_pair_events_dropped_by_single_guard": int(pair_events_dropped_by_single_guard) if 'pair_events_dropped_by_single_guard' in locals() else 0,
        "n_pair_strains_empty_after_single_guard": int(pair_strains_empty_after_single_guard) if 'pair_strains_empty_after_single_guard' in locals() else 0,
        "n_screened_strains": int(strain_df["screen_pass"].sum()) if not strain_df.empty and "screen_pass" in strain_df.columns else 0,
        "selection_mode": selection_mode,
        "screen_base_prob_threshold": float(screen_base_prob_threshold),
        "screen_max_single_importance": float(screen_max_single_importance),
        "bootstrap_iters": int(bootstrap_iters),
        "bootstrap_alpha": float(bootstrap_alpha),
        "seed": int(seed),
    }
    with (output_dir / "mutcomb_manifest.json").open("w", encoding="utf-8") as f:
        json.dump(manifest, f, ensure_ascii=True, indent=2)

    skipped_unscreened = int(pair_skipped_unscreened) if 'pair_skipped_unscreened' in locals() else 0
    dropped_events = int(pair_events_dropped_by_single_guard) if 'pair_events_dropped_by_single_guard' in locals() else 0
    empty_after_guard = int(pair_strains_empty_after_single_guard) if 'pair_strains_empty_after_single_guard' in locals() else 0
    print(
        f"[done] single rows={len(single_df)}, pair rows={len(pair_df)}, screened strains={(int(strain_df['screen_pass'].sum()) if not strain_df.empty and 'screen_pass' in strain_df.columns else 0)}, skipped_unscreened={skipped_unscreened}, dropped_events_by_single_guard={dropped_events}, strains_empty_after_single_guard={empty_after_guard}"
    )
    print(f"[done] outputs written to {output_dir}")
    return manifest


def main() -> None:
    args = parse_args()

    experiment_dir = Path(args.experiment_dir).expanduser().resolve()
    data_root = Path(args.data_root).expanduser().resolve()
    device = resolve_device(int(args.use_gpu))

    if args.labels_csv:
        label_file = Path(args.labels_csv).expanduser().resolve()
    else:
        label_file = data_root / f"{args.dataset}_result.csv"

    if not label_file.is_file():
        raise FileNotFoundError(f"Label file not found: {label_file}")

    if str(args.drug).strip().lower() == "all":
        drugs = _list_predictable_drugs(label_file)
        if not drugs:
            raise ValueError(f"No analyzable drugs could be parsed from {label_file}")
    else:
        phenotype_df = read_phenotype_csv(str(label_file))
        result_columns = [col for col in phenotype_df.columns if col != "Run"]
        result_column, canonical_abbr = resolve_drug_abbreviations(args.drug, result_columns)
        drugs = [(result_column, canonical_abbr)]

    timestamp = datetime.now().strftime("%Y%m%d%H%M%S")
    summary_rows: List[Dict[str, Any]] = []
    skipped_rows: List[Dict[str, Any]] = []

    for result_column, canonical_abbr in drugs:
        try:
            drug_label_map = _load_drug_label_map(label_file, result_column)
            analysis_data_path = _find_analysis_data_path(
                experiment_dir,
                canonical_abbr,
                args.dataset,
                args.analysis_data_path or None,
            )
            model_path = _find_model_path(experiment_dir, canonical_abbr, args.dataset, args.model_path or None)
            output_dir = _prepare_output_dir(experiment_dir, canonical_abbr, args.dataset, args.split, args.output_dir)
            mutation_single_path = Path(args.mutation_single_path).expanduser().resolve() if args.mutation_single_path else None
            mutation_mean_path = Path(args.mutation_mean_path).expanduser().resolve() if args.mutation_mean_path else None

            manifest = _mutcomb_for_drug(
                experiment_dir=experiment_dir,
                dataset=args.dataset,
                drug=canonical_abbr,
                split=args.split,
                model_path=model_path,
                analysis_data_path=analysis_data_path,
                output_dir=output_dir,
                device=device,
                batch_size=args.batch_size,
                max_strains=args.max_strains,
                selection_mode=args.selection_mode,
                drug_label_map=drug_label_map,
                screen_base_prob_threshold=float(args.screen_base_prob_threshold),
                screen_max_single_importance=float(args.screen_max_single_importance),
                bootstrap_iters=args.bootstrap_iters,
                bootstrap_alpha=args.bootstrap_alpha,
                seed=args.seed,
                mutation_single_path=mutation_single_path,
                mutation_mean_path=mutation_mean_path,
            )

            summary_rows.append(
                {
                    "drug": canonical_abbr,
                    "result_column": result_column,
                    "output_dir": str(output_dir),
                    "model_path": str(model_path),
                    "analysis_data_path": str(analysis_data_path),
                    "n_strains_selected": int(manifest["n_strains_selected"]),
                    "n_single_rows": int(manifest["n_single_rows"]),
                    "n_pair_rows": int(manifest["n_pair_rows"]),
                }
            )
        except FileNotFoundError as exc:
            skipped_rows.append(
                {
                    "drug": canonical_abbr,
                    "result_column": result_column,
                    "reason": str(exc),
                }
            )
            print(f"[skip] {canonical_abbr}: {exc}")
            continue
        except ValueError as exc:
            skipped_rows.append(
                {
                    "drug": canonical_abbr,
                    "result_column": result_column,
                    "reason": str(exc),
                }
            )
            print(f"[skip] {canonical_abbr}: {exc}")
            continue

    # summary_df = pd.DataFrame(summary_rows)
    # summary_path = experiment_dir / "analysis_mutcomb" / f"mutcomb_summary_{args.dataset}_{args.split}_{timestamp}.csv"
    # summary_path.parent.mkdir(parents=True, exist_ok=True)
    # summary_df.to_csv(summary_path, index=False)
    # if skipped_rows:
    #     skipped_df = pd.DataFrame(skipped_rows)
    #     skipped_path = experiment_dir / "analysis_mutcomb" / f"mutcomb_skipped_{args.dataset}_{args.split}_{timestamp}.csv"
    #     skipped_df.to_csv(skipped_path, index=False)
    #     print(f"[done] skipped drugs written to {skipped_path}")
    # print(f"[done] analysis summary written to {summary_path}")


if __name__ == "__main__":
    main()
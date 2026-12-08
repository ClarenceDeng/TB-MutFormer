#!/usr/bin/env python3
"""Analyze novel candidate mutations with lineage-specific diagnostics and lineage-stratified Mantel-Haenszel tests.

Definition of novel candidate mutation in this script:
- Mutation not in WHO rank 1/2 set for the same drug (WHO rank 3-5 kept as annotation if present)
- From per-strain mutation table under analysis/<drug>/<dataset>_<split>/mutation_importance_per_strain.csv

Extra annotation:
- novel_gene_mutation = 1 if mutation belongs to a gene with new_flag=1 in
  the resolved drug genegrid table (prefer `data/drug_genegrid_ext_completed.csv`)
  and (new_drug is empty OR contains current drug)

Output (tables):
- <experiment_dir>/analyze_noval/candidate_mutations_all.csv
- <experiment_dir>/analyze_noval/candidate_mutations_significant.csv
"""

from __future__ import annotations

import argparse
import ast
import math
from pathlib import Path
from typing import Any, Dict, List, Optional, Set, Tuple

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


EXCLUDED_BUBBLE_DRUGS = {"BDQ", "CFZ", "DLM", "LZD", "PAS", "OFX", "MFX", "LFX"}
MAIN_TEXT_BUBBLE_DRUGS = ["RIF", "INH", "EMB", "AMK"]
PACKAGE_ROOT = Path(__file__).resolve().parents[2]


def _normalize_text(v: Any) -> str:
    if v is None:
        return ""
    if isinstance(v, float) and np.isnan(v):
        return ""
    return str(v).strip()


def _safe_int(v: Any, default: int = 0) -> int:
    try:
        return int(v)
    except Exception:
        return int(default)


def _parse_literal_list(raw_value: Any) -> List[Any]:
    if isinstance(raw_value, list):
        return raw_value
    if raw_value is None:
        return []
    text = str(raw_value).strip()
    if not text:
        return []
    try:
        parsed = ast.literal_eval(text)
    except Exception:
        return []
    if isinstance(parsed, (list, tuple, set)):
        return list(parsed)
    return [parsed]


def _resolve_genegrid_path(raw_path: Any, data_root: Path) -> Path:
    requested = Path(str(raw_path)).expanduser() if _normalize_text(raw_path) else None
    expected = requested if requested is not None else data_root / "drug_genegrid_ext_completed.csv"
    if not expected.is_file():
        raise FileNotFoundError(f"Could not resolve genegrid csv; expected: {expected}")
    return expected.resolve()


def _load_csv(path: Path, **kwargs: Any) -> pd.DataFrame:
    last_error: Optional[Exception] = None
    for encoding in ("utf-8", "utf-8-sig", "gb18030", "latin1"):
        try:
            return pd.read_csv(path, low_memory=False, encoding=encoding, **kwargs)
        except UnicodeDecodeError as exc:
            last_error = exc
    if last_error is not None:
        raise last_error
    return pd.read_csv(path, low_memory=False, **kwargs)


def _norm_gene_name(g: Any) -> str:
    return _normalize_text(g).replace("+", "-")


def _build_who_rank_index(who_csv: Path) -> Dict[Tuple[str, str, str], int]:
    who_df = _load_csv(who_csv)
    idx: Dict[Tuple[str, str, str], int] = {}
    for row in who_df.itertuples(index=False):
        drug = _normalize_text(getattr(row, "drug", "")).upper()
        gene = _norm_gene_name(getattr(row, "gene", ""))
        mut = _normalize_text(getattr(row, "mutation", ""))
        if not drug or not gene or not mut:
            continue
        rank = pd.to_numeric(getattr(row, "mut_rank", np.nan), errors="coerce")
        if not np.isfinite(rank):
            continue
        idx[(drug, gene, mut)] = int(rank)
    return idx


def _event_to_who_gene_mut(gene_name: str, site_label: str) -> Tuple[str, str]:
    """Map mutation row to WHO key style: (gene, mutation string).

    For labels like 'katG:p.Ser315Thr' => gene='katG', mutation='p.Ser315Thr'.
    Fallback to row gene name when prefix absent.
    """
    s = _normalize_text(site_label)
    if ":" in s:
        left, right = s.split(":", 1)
        g = _norm_gene_name(left)
        m = _normalize_text(right)
        if g and m:
            return g, m
    return _norm_gene_name(gene_name), s


def _read_split_record(split_csv: Path) -> pd.DataFrame:
    df = _load_csv(
        split_csv,
        usecols=lambda c: c in {"strain_id", "label", "lineage", "cohort", "split"},
    )
    required = {"strain_id", "label", "lineage"}
    if not required.issubset(set(df.columns)):
        miss = sorted(required - set(df.columns))
        raise ValueError(f"split record missing columns: {miss} ({split_csv})")
    out = df[["strain_id", "label", "lineage"]].copy()
    if "cohort" in df.columns:
        out["cohort"] = df["cohort"].astype(str).str.strip()
    else:
        out["cohort"] = "development"
    out["strain_id"] = out["strain_id"].astype(str).str.strip()
    out["label"] = pd.to_numeric(out["label"], errors="coerce")
    out["lineage"] = pd.to_numeric(out["lineage"], errors="coerce")
    out = out[out["strain_id"] != ""].copy()
    return out


def _build_novel_gene_set(genegrid_csv: Path, drug: str) -> Set[str]:
    df = _load_csv(genegrid_csv)
    drug_u = drug.upper()
    novel_genes: Set[str] = set()

    for row in df.itertuples(index=False):
        new_flag = _safe_int(getattr(row, "new_flag", 0), 0)
        if new_flag != 1:
            continue

        new_drug_raw = getattr(row, "new_drug", "")
        tokens = {
            _normalize_text(x).strip("'\"").upper()
            for x in _parse_literal_list(new_drug_raw)
            if _normalize_text(x)
        }
        # empty -> applies to all drugs
        if tokens and drug_u not in tokens:
            continue

        genes_raw = getattr(row, "Gene(s)", "") if hasattr(row, "Gene(s)") else getattr(row, "_asdict", lambda: {})().get("Gene(s)", "")
        genes = _parse_literal_list(genes_raw)
        if not genes:
            # fallback to GenGrid / resolved_gff_gene
            gg = _norm_gene_name(getattr(row, "GenGrid", ""))
            rg = _norm_gene_name(getattr(row, "resolved_gff_gene", ""))
            for g in [gg, rg]:
                if g:
                    for x in g.split("-"):
                        x2 = _normalize_text(x)
                        if x2:
                            novel_genes.add(x2)
            continue

        for g in genes:
            gg = _norm_gene_name(g)
            if gg:
                for x in gg.split("-"):
                    x2 = _normalize_text(x)
                    if x2:
                        novel_genes.add(x2)

    return novel_genes


def _build_stratum_counts(
    carrier_counts: pd.DataFrame,
    universe_counts: pd.DataFrame,
) -> pd.DataFrame:
    """Construct carrier/non-carrier 2x2 counts per lineage for one event."""
    counts_lookup = {
        (row.lineage, row.label): int(row.n)
        for row in carrier_counts.itertuples(index=False)
    }
    rows: List[Dict[str, Any]] = []

    for lineage, totals in universe_counts.iterrows():
        total_s = int(totals.get(0, 0))
        total_r = int(totals.get(1, 0))
        carrier_s = int(counts_lookup.get((lineage, 0), 0))
        carrier_r = int(counts_lookup.get((lineage, 1), 0))
        noncarrier_s = max(0, total_s - carrier_s)
        noncarrier_r = max(0, total_r - carrier_r)
        rows.append(
            {
                "lineage": lineage,
                "n": int(total_s + total_r),
                "n_carrier": int(carrier_s + carrier_r),
                "n_noncarrier": int(noncarrier_s + noncarrier_r),
                "carrier_susceptible": carrier_s,
                "carrier_resistant": carrier_r,
                "noncarrier_susceptible": noncarrier_s,
                "noncarrier_resistant": noncarrier_r,
            }
        )

    return pd.DataFrame(rows)


def _compute_lineage_specific_stats(stratum_df: pd.DataFrame) -> Dict[str, Any]:
    """Compute lineage-specific association summary from per-lineage counts."""
    rows = []
    for row in stratum_df.itertuples(index=False):
        lin = row.lineage
        if not np.isfinite(lin):
            continue
        n = int(row.n)
        n_car = int(row.n_carrier)
        n_non = int(row.n_noncarrier)
        if n < 5 or n_car == 0 or n_non == 0:
            continue

        p_car = float(row.carrier_resistant) / float(n_car)
        p_non = float(row.noncarrier_resistant) / float(n_non)
        rd = p_car - p_non
        v = (p_car * (1 - p_car) / max(1, n_car)) + (p_non * (1 - p_non) / max(1, n_non))
        z = rd / np.sqrt(v) if v > 0 else np.nan
        rows.append(
            {
                "lineage": int(lin),
                "n": n,
                "n_carrier": n_car,
                "n_noncarrier": n_non,
                "p_res_carrier": p_car,
                "p_res_noncarrier": p_non,
                "risk_diff": rd,
                "z": float(z) if np.isfinite(z) else np.nan,
            }
        )

    if not rows:
        return {
            "lineage_specific_n_lineages": 0,
            "lineage_specific_max_abs_rd": np.nan,
            "lineage_specific_best_lineage": np.nan,
            "lineage_specific_best_rd": np.nan,
            "lineage_specific_best_z": np.nan,
        }

    t = pd.DataFrame(rows)
    best_idx = t["risk_diff"].abs().idxmax()
    best = t.loc[best_idx]
    return {
        "lineage_specific_n_lineages": int(len(t)),
        "lineage_specific_max_abs_rd": float(t["risk_diff"].abs().max()),
        "lineage_specific_best_lineage": int(best["lineage"]),
        "lineage_specific_best_rd": float(best["risk_diff"]),
        "lineage_specific_best_z": float(best["z"]) if np.isfinite(best["z"]) else np.nan,
    }


def _lineage_stratified_mh_effect(stratum_df: pd.DataFrame) -> Dict[str, Any]:
    """Lineage-stratified Mantel-Haenszel common odds ratio from per-lineage counts."""
    num = 0.0
    den = 0.0
    var_inv = 0.0
    strata = 0

    for row in stratum_df.itertuples(index=False):
        lin = row.lineage
        if not np.isfinite(lin):
            continue

        a = float(row.carrier_resistant)
        b = float(row.carrier_susceptible)
        c = float(row.noncarrier_resistant)
        d = float(row.noncarrier_susceptible)
        n = a + b + c + d
        if n <= 0:
            continue

        a2, b2, c2, d2 = a + 0.5, b + 0.5, c + 0.5, d + 0.5
        n2 = a2 + b2 + c2 + d2
        num += (a2 * d2) / n2
        den += (b2 * c2) / n2

        var = (1.0 / a2) + (1.0 / b2) + (1.0 / c2) + (1.0 / d2)
        if var > 0:
            var_inv += 1.0 / var
        strata += 1

    if strata == 0 or den <= 0 or num <= 0:
        return {
            "mh_strata": int(strata),
            "mh_common_or": np.nan,
            "mh_log_or": np.nan,
            "mh_z": np.nan,
        }

    common_or = num / den
    log_or = float(np.log(common_or))
    z = log_or * np.sqrt(var_inv) if var_inv > 0 else np.nan
    return {
        "mh_strata": int(strata),
        "mh_common_or": float(common_or),
        "mh_log_or": log_or,
        "mh_z": float(z) if np.isfinite(z) else np.nan,
    }


def _analyze_one_drug(
    experiment_dir: Path,
    data_root: Path,
    drug: str,
    dataset: str,
    split: str,
    who_rank_idx: Dict[Tuple[str, str, str], int],
    novel_genes: Set[str],
    *,
    analysis_dir: Optional[Path] = None,
    split_records_dir: Optional[Path] = None,
) -> pd.DataFrame:
    analysis_root = analysis_dir if analysis_dir is not None else experiment_dir / "analysis"
    split_root = split_records_dir if split_records_dir is not None else experiment_dir / "split_records"
    mut_path = analysis_root / drug / f"{dataset}_{split}" / "mutation_importance_per_strain.csv"
    if not mut_path.is_file():
        return pd.DataFrame()

    split_path = split_root / f"{drug}_{dataset}_split.csv"
    if not split_path.is_file():
        return pd.DataFrame()

    mut_df = _load_csv(
        mut_path,
        usecols=[
            "strain_id",
            "gene_name",
            "site_label",
            "mutation_key",
            "mutation_label",
            "event_type",
            "importance_abs",
            "importance_signed",
        ],
    )
    if mut_df.empty:
        return pd.DataFrame()

    split_df = _read_split_record(split_path)
    if split_df.empty:
        return pd.DataFrame()

    # Keep rows with valid labels for R/S testing.
    split_df = split_df[split_df["label"].isin([0, 1])].copy()

    # Event key and WHO rank annotation.
    mut_df["gene_name"] = mut_df["gene_name"].astype(str)
    mut_df["site_label"] = mut_df["site_label"].astype(str)
    mut_df["gene_norm"] = mut_df["gene_name"].map(_norm_gene_name)
    site_split = mut_df["site_label"].str.split(":", n=1, expand=True)
    has_prefix = site_split.shape[1] > 1
    if has_prefix:
        mut_df["who_gene"] = site_split[0].map(_norm_gene_name)
        mut_df["who_mutation"] = site_split[1].fillna("")
        no_prefix_mask = mut_df["who_mutation"].astype(str).str.strip() == ""
        mut_df.loc[no_prefix_mask, "who_gene"] = mut_df.loc[no_prefix_mask, "gene_norm"]
        mut_df.loc[no_prefix_mask, "who_mutation"] = mut_df.loc[no_prefix_mask, "site_label"]
    else:
        mut_df["who_gene"] = mut_df["gene_norm"]
        mut_df["who_mutation"] = mut_df["site_label"]
    mut_df["who_rank"] = [
        who_rank_idx.get((drug, g, m), np.nan)
        for g, m in zip(mut_df["who_gene"], mut_df["who_mutation"])
    ]
    mut_df["who_rank"] = pd.to_numeric(mut_df["who_rank"], errors="coerce")

    # Candidate = exclude WHO rank 1/2.
    cand = mut_df[(~mut_df["who_rank"].isin([1, 2]))].copy()
    if cand.empty:
        return pd.DataFrame()

    # Mark novel_gene_mutation using genegrid new_flag/new_drug.
    cand["novel_gene_mutation"] = cand["gene_norm"].isin(novel_genes).astype(int)

    # Build event identity by mutation_key (fallback site_label).
    cand["event_id"] = cand["mutation_key"].astype(str)
    cand.loc[cand["event_id"].isna() | (cand["event_id"].str.strip() == ""), "event_id"] = cand["site_label"].astype(str)

    # Deduplicate per (strain, event).
    evt_carrier = (
        cand[["strain_id", "event_id", "gene_name", "site_label", "mutation_label", "event_type", "who_rank", "novel_gene_mutation"]]
        .drop_duplicates(subset=["strain_id", "event_id"])
        .copy()
    )

    # Candidate-level metadata (from first occurrence + aggregated importance).
    imp_df = (
        cand.groupby("event_id", as_index=False)
        .agg(
            gene_name=("gene_name", "first"),
            site_label=("site_label", "first"),
            mutation_label=("mutation_label", "first"),
            event_type=("event_type", "first"),
            who_rank=("who_rank", "first"),
            novel_gene_mutation=("novel_gene_mutation", "max"),
            mean_abs_importance=("importance_abs", "mean"),
            mean_signed_importance=("importance_signed", "mean"),
            carrier_rows=("strain_id", "count"),
        )
    )

    # Universe samples for this drug (R/S only).
    universe = split_df[["strain_id", "label", "lineage", "cohort"]].drop_duplicates(subset=["strain_id"]).copy()
    universe["strain_id"] = universe["strain_id"].astype(str).str.strip()
    universe["cohort"] = universe["cohort"].astype(str).str.strip().replace({"": "development"})
    n_total = int(len(universe))
    if n_total == 0:
        return pd.DataFrame()
    n_total_development = int((universe["cohort"] == "development").sum())
    n_total_external = int(n_total - n_total_development)

    universe_counts = (
        universe.groupby(["lineage", "label"])
        .size()
        .unstack(fill_value=0)
        .rename_axis(index="lineage", columns="label")
    )
    for label_value in [0, 1]:
        if label_value not in universe_counts.columns:
            universe_counts[label_value] = 0
    universe_counts = universe_counts[[0, 1]].sort_index()

    carrier_labeled = (
        evt_carrier[["strain_id", "event_id"]]
        .assign(strain_id=lambda d: d["strain_id"].astype(str).str.strip())
        .merge(universe, on="strain_id", how="inner")
        .drop_duplicates(subset=["strain_id", "event_id"])
    )
    if carrier_labeled.empty:
        return pd.DataFrame()

    carrier_counts = (
        carrier_labeled.groupby(["event_id", "lineage", "label"], as_index=False)
        .size()
        .rename(columns={"size": "n"})
    )
    imp_lookup = {str(row.event_id): row for row in imp_df.itertuples(index=False)}

    results: List[Dict[str, Any]] = []
    for event_id, event_counts in carrier_counts.groupby("event_id", sort=False):
        event_id = str(event_id)
        row = imp_lookup.get(event_id)
        if row is None:
            continue

        stratum_df = _build_stratum_counts(event_counts[["lineage", "label", "n"]], universe_counts)
        n_carrier = int(stratum_df["n_carrier"].sum())
        n_noncarrier = int(stratum_df["n_noncarrier"].sum())
        if n_carrier == 0 or n_noncarrier == 0:
            continue

        carrier_resistant = int(stratum_df["carrier_resistant"].sum())
        noncarrier_resistant = int(stratum_df["noncarrier_resistant"].sum())
        p_res_car = float(carrier_resistant) / float(n_carrier)
        p_res_non = float(noncarrier_resistant) / float(n_noncarrier)
        risk_diff = p_res_car - p_res_non
        v = (p_res_car * (1 - p_res_car) / max(1, n_carrier)) + (p_res_non * (1 - p_res_non) / max(1, n_noncarrier))
        z_unadj = risk_diff / np.sqrt(v) if v > 0 else np.nan

        lin_spec = _compute_lineage_specific_stats(stratum_df)
        lin_adj = _lineage_stratified_mh_effect(stratum_df)

        carrier_events = carrier_labeled[carrier_labeled["event_id"].astype(str) == event_id]
        carrier_dev = int((carrier_events["cohort"] == "development").sum())
        carrier_ext = int((carrier_events["cohort"] == "external_PRJEB2138").sum())

        results.append(
            {
                "drug": drug,
                "event_id": event_id,
                "gene_name": row.gene_name,
                "site_label": row.site_label,
                "mutation_label": row.mutation_label,
                "event_type": row.event_type,
                "who_rank": int(row.who_rank) if np.isfinite(row.who_rank) else np.nan,
                "novel_gene_mutation": int(row.novel_gene_mutation),
                "mean_abs_importance": float(row.mean_abs_importance) if np.isfinite(row.mean_abs_importance) else np.nan,
                "mean_signed_importance": float(row.mean_signed_importance) if np.isfinite(row.mean_signed_importance) else np.nan,
                "n_total": n_total,
                "n_total_development": n_total_development,
                "n_total_external": n_total_external,
                "n_carrier": n_carrier,
                "n_carrier_development": carrier_dev,
                "n_carrier_external": carrier_ext,
                "cohort_replicated": bool(carrier_dev > 0 and carrier_ext > 0),
                "n_noncarrier": n_noncarrier,
                "res_rate_carrier": p_res_car,
                "res_rate_noncarrier": p_res_non,
                "risk_diff_unadjusted": risk_diff,
                "z_unadjusted": float(z_unadj) if np.isfinite(z_unadj) else np.nan,
                **lin_spec,
                **lin_adj,
            }
        )

    return pd.DataFrame(results)


def _is_significant_like(df: pd.DataFrame) -> pd.Series:
    """Heuristic significance filter for screening table.

    Keep candidates with either:
    - |z_unadjusted| >= 2.0, or
    - |mh_z| >= 2.0
    and n_carrier >= 5.
    """
    z1 = pd.to_numeric(df.get("z_unadjusted"), errors="coerce").abs()
    z2 = pd.to_numeric(df.get("mh_z"), errors="coerce").abs()
    n_car = pd.to_numeric(df.get("n_carrier"), errors="coerce")
    return ((z1 >= 2.0) | (z2 >= 2.0)) & (n_car >= 5)


def _derive_direction(risk_diff_unadjusted: Any, mh_log_or: Any) -> str:
    """Return human-readable effect direction.

    Priority uses the lineage-stratified Mantel-Haenszel effect (mh_log_or) when available;
    falls back to unadjusted risk difference.
    """
    mh = pd.to_numeric(mh_log_or, errors="coerce")
    rd = pd.to_numeric(risk_diff_unadjusted, errors="coerce")

    if np.isfinite(mh):
        if mh > 0:
            return "increase_resistance_risk"
        if mh < 0:
            return "decrease_resistance_risk"
        return "neutral"

    if np.isfinite(rd):
        if rd > 0:
            return "increase_resistance_risk"
        if rd < 0:
            return "decrease_resistance_risk"
        return "neutral"

    return "unknown"


def _derive_lineage_confounded_flag(z_unadjusted: Any, mh_z: Any) -> int:
    """1 if unstratified evidence is strong but lineage-stratified evidence is weak."""
    z1 = pd.to_numeric(z_unadjusted, errors="coerce")
    z2 = pd.to_numeric(mh_z, errors="coerce")
    unadj_sig = bool(np.isfinite(z1) and abs(float(z1)) >= 2.0)
    adj_not_sig = bool((not np.isfinite(z2)) or (abs(float(z2)) < 2.0))
    return int(unadj_sig and adj_not_sig)


def _derive_lineage_specific_flag(row: pd.Series) -> int:
    """1 when signal looks lineage-specific rather than globally consistent.

    Rule:
    - At least 2 informative lineages
    - Best lineage-specific z is strong (|z|>=2)
    - Common adjusted effect is weak (|mh_z|<2 or NaN)
    """
    n_lin = pd.to_numeric(row.get("lineage_specific_n_lineages"), errors="coerce")
    best_z = pd.to_numeric(row.get("lineage_specific_best_z"), errors="coerce")
    mh_z = pd.to_numeric(row.get("mh_z"), errors="coerce")

    enough_lineages = bool(np.isfinite(n_lin) and float(n_lin) >= 2)
    strong_lineage = bool(np.isfinite(best_z) and abs(float(best_z)) >= 2.0)
    weak_common = bool((not np.isfinite(mh_z)) or (abs(float(mh_z)) < 2.0))
    return int(enough_lineages and strong_lineage and weak_common)


def _prepare_candidate_gene_bubble_summary(sig: pd.DataFrame) -> pd.DataFrame:
    """Aggregate significant single-mutation candidates to drug-specific gene level."""
    if sig is None or sig.empty:
        return pd.DataFrame()

    work = sig.copy()
    work["drug"] = work["drug"].astype(str).str.strip().str.upper()
    work = work[~work["drug"].isin(EXCLUDED_BUBBLE_DRUGS)].copy()
    work["mean_abs_importance"] = pd.to_numeric(work["mean_abs_importance"], errors="coerce")
    work["mh_z_abs"] = pd.to_numeric(work.get("mh_z"), errors="coerce").abs()
    work["z_unadj_abs"] = pd.to_numeric(work.get("z_unadjusted"), errors="coerce").abs()
    work["evidence_strength"] = work["mh_z_abs"]
    work.loc[~np.isfinite(work["evidence_strength"]), "evidence_strength"] = work.loc[~np.isfinite(work["evidence_strength"]), "z_unadj_abs"]
    work["n_carrier"] = pd.to_numeric(work["n_carrier"], errors="coerce")
    work["novel_gene_mutation"] = pd.to_numeric(work["novel_gene_mutation"], errors="coerce").fillna(0).astype(int)
    work["gene_name"] = work["gene_name"].astype(str).str.strip()
    work = work[(work["gene_name"] != "") & np.isfinite(work["mean_abs_importance"]) & np.isfinite(work["evidence_strength"])].copy()
    if work.empty:
        return pd.DataFrame()

    gene_df = (
        work.groupby(["drug", "gene_name"], as_index=False)
        .agg(
            n_events=("event_id", "nunique"),
            total_carriers=("n_carrier", "sum"),
            mean_abs_importance=("mean_abs_importance", "mean"),
            max_abs_importance=("mean_abs_importance", "max"),
            max_evidence_strength=("evidence_strength", "max"),
            mean_evidence_strength=("evidence_strength", "mean"),
            novel_gene_mutation=("novel_gene_mutation", "max"),
        )
    )
    return gene_df


def _draw_candidate_gene_bubble_panels(
    gene_df: pd.DataFrame,
    out_path: Path,
    *,
    selected_drugs: List[str],
    title: str,
    ncols: int,
    top_n_per_drug: int,
    figsize: Tuple[float, float],
) -> Optional[Path]:
    if gene_df.empty or not selected_drugs:
        return None

    plot_df = gene_df[gene_df["drug"].isin(selected_drugs)].copy()
    if plot_df.empty:
        return None

    # Nature Methods-style restrained palette.
    base_known = "#6F8FA3"   # muted blue-gray
    base_novel = "#C46A5A"   # muted terracotta
    edge_color = "#2F2F2F"

    cmin = float(np.nanmin(plot_df["total_carriers"].to_numpy(dtype=float))) if len(plot_df) else 0.0
    cmax = float(np.nanmax(plot_df["total_carriers"].to_numpy(dtype=float))) if len(plot_df) else 1.0
    if not np.isfinite(cmin):
        cmin = 0.0
    if not np.isfinite(cmax) or cmax <= cmin:
        cmax = cmin + 1.0

    drugs = [d for d in selected_drugs if d in set(plot_df["drug"].astype(str))]
    n_panels = len(drugs)
    if n_panels == 0:
        return None
    nrows = int(math.ceil(n_panels / ncols))
    fig, axes = plt.subplots(nrows, ncols, figsize=figsize, facecolor="white", squeeze=False)
    axes_flat = axes.flatten()

    for ax in axes_flat[n_panels:]:
        ax.set_visible(False)

    for ax, drug in zip(axes_flat, drugs, strict=False):
        sub = plot_df[plot_df["drug"] == drug].copy()
        sub = sub.sort_values(
            ["novel_gene_mutation", "max_evidence_strength", "mean_abs_importance", "n_events"],
            ascending=[False, False, False, False],
        ).head(int(top_n_per_drug)).copy()
        sub = sub.sort_values(["mean_abs_importance", "max_evidence_strength"], ascending=[True, True]).reset_index(drop=True)

        x = sub["mean_abs_importance"].to_numpy(dtype=float)
        y = sub["max_evidence_strength"].to_numpy(dtype=float)
        carriers = sub["total_carriers"].to_numpy(dtype=float)
        labels = sub["gene_name"].astype(str).tolist()
        novel_mask = sub["novel_gene_mutation"].astype(int).to_numpy(dtype=int)
        bubble_sizes = 120.0 + 980.0 * ((carriers - cmin) / (cmax - cmin))
        colors = [base_novel if is_novel else base_known for is_novel in novel_mask]

        ax.scatter(
            x,
            y,
            s=bubble_sizes,
            c=colors,
            alpha=0.82,
            edgecolors=edge_color,
            linewidths=0.6,
            zorder=3,
        )

        importance_threshold = float(np.nanmedian(x)) if len(x) else np.nan
        evidence_threshold = float(np.nanmedian(y)) if len(y) else np.nan
        for xi, yi, lab, is_novel in zip(x, y, labels, novel_mask, strict=False):
            if is_novel or xi >= importance_threshold or yi >= evidence_threshold:
                ax.text(
                    xi + 0.002,
                    yi + 0.03,
                    lab,
                    fontsize=7.6 if n_panels > 4 else 8.0,
                    color="#222222",
                    ha="left",
                    va="bottom",
                    zorder=4,
                )

        ax.set_title(drug, fontsize=11.5, fontweight="bold", pad=8)
        ax.set_xlabel("Mean absolute importance", fontsize=9.5)
        ax.set_ylabel("Max lineage-stratified MH evidence |z|", fontsize=9.5)
        ax.grid(True, axis="both", linestyle="--", linewidth=0.6, alpha=0.22, zorder=0)
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
        ax.tick_params(labelsize=8)

    fig.suptitle(title, fontsize=13.5, fontweight="bold", y=0.995)

    from matplotlib.patches import Patch

    class_handles = [
        Patch(facecolor=base_known, edgecolor=edge_color, label="Not novel for this drug"),
        Patch(facecolor=base_novel, edgecolor=edge_color, label="Novel for this drug in GeneGrid"),
    ]
    fig.legend(handles=class_handles, loc="upper center", bbox_to_anchor=(0.5, 0.045), ncol=2, frameon=True, framealpha=0.92, fontsize=7.8)

    carriers_all = plot_df["total_carriers"].to_numpy(dtype=float)
    size_quantiles = np.quantile(carriers_all, [0.25, 0.5, 0.75]) if len(carriers_all) >= 4 else np.unique(carriers_all)
    size_quantiles = [float(v) for v in size_quantiles if np.isfinite(v)]
    size_quantiles = sorted(set(max(1.0, round(v, 1)) for v in size_quantiles))[:3]
    size_handles = []
    for v in size_quantiles:
        s = 120.0 + 980.0 * ((v - cmin) / (cmax - cmin))
        size_handles.append(axes_flat[0].scatter([], [], s=s, color="#D9D9D9", edgecolors=edge_color, linewidths=0.5, alpha=0.9, label=f"carrier sum {v:g}"))
    if size_handles:
        fig.legend(handles=size_handles, loc="upper center", bbox_to_anchor=(0.5, 0.0), ncol=max(1, len(size_handles)), frameon=True, framealpha=0.92, fontsize=7.6, title="Bubble size")

    fig.tight_layout(rect=[0.02, 0.07, 1.0, 0.95])
    fig.savefig(out_path, dpi=320, bbox_inches="tight")
    plt.close(fig)
    return out_path


def _plot_candidate_gene_bubble(sig: pd.DataFrame, out_dir: Path) -> Tuple[Optional[Path], Optional[Path]]:
    """Aggregate significant single-mutation candidates to drug-specific gene level and draw both supplement and main-text bubble plots.

    x: mean absolute importance
    y: lineage-stratified MH evidence (|mh_z|, fallback |z_unadjusted|)
    bubble size: total carrier burden across significant events
    color: novel_gene_mutation flag
    """
    gene_df = _prepare_candidate_gene_bubble_summary(sig)
    if gene_df.empty:
        return None, None

    by_drug_path = _draw_candidate_gene_bubble_panels(
        gene_df,
        out_dir / "candidate_gene_bubble_by_drug.png",
        selected_drugs=sorted(gene_df["drug"].astype(str).unique().tolist()),
        title="Drug-specific candidate resistance gene bubbles",
        ncols=3,
        top_n_per_drug=18,
        figsize=(11.6, 12.0),
    )

    main_drugs = [d for d in MAIN_TEXT_BUBBLE_DRUGS if d in set(gene_df["drug"].astype(str).unique())]
    main_path = _draw_candidate_gene_bubble_panels(
        gene_df,
        out_dir / "candidate_gene_bubble.png",
        selected_drugs=main_drugs,
        title="Representative candidate resistance genes",
        ncols=2,
        top_n_per_drug=12,
        figsize=(7.1, 5.9),
    )

    gene_df.to_csv(out_dir / "candidate_gene_bubble_by_drug_summary.csv", index=False, encoding="utf-8-sig")
    if main_drugs:
        gene_df[gene_df["drug"].isin(main_drugs)].to_csv(out_dir / "candidate_gene_bubble_main_summary.csv", index=False, encoding="utf-8-sig")
    return by_drug_path, main_path


def main() -> None:
    parser = argparse.ArgumentParser(description="Analyze novel candidate mutations with lineage-specific diagnostics and lineage-stratified Mantel-Haenszel tests.")
    parser.add_argument("--experiment_dir", type=str, required=True)
    parser.add_argument("--data_root", type=str, default=str(PACKAGE_ROOT / "data"), help="Data root (default: <package root>/data)")
    parser.add_argument("--dataset", type=str, default="final")
    parser.add_argument("--split", type=str, default="all")
    parser.add_argument("--who_csv", type=str, default=str(PACKAGE_ROOT / "data" / "WHO_mut.csv"), help="WHO mutation catalogue (default: <package root>/data/WHO_mut.csv)")
    parser.add_argument("--genegrid_csv", type=str, default="")
    parser.add_argument("--analysis_dir", type=str, default="", help="Analysis root directory name (default: analysis; use analysis_joint_all_data for the joint analysis)")
    parser.add_argument("--split_records_dir", type=str, default="", help="split_records root directory name (default: split_records; use joint_split_records for the joint analysis)")
    args = parser.parse_args()

    experiment_dir = Path(args.experiment_dir).expanduser().resolve()
    data_root = Path(args.data_root).expanduser().resolve()
    who_csv = Path(args.who_csv).expanduser().resolve()
    genegrid_csv = _resolve_genegrid_path(args.genegrid_csv, data_root)
    analysis_dir = Path(args.analysis_dir).expanduser().resolve() if args.analysis_dir else None
    split_records_dir = Path(args.split_records_dir).expanduser().resolve() if args.split_records_dir else None

    out_dir = experiment_dir / "analyze_noval"
    out_dir.mkdir(parents=True, exist_ok=True)
    print(f"[info] using genegrid csv: {genegrid_csv}")

    who_rank_idx = _build_who_rank_index(who_csv)

    # Drug list inferred from split records for this dataset.
    split_dir = split_records_dir if split_records_dir is not None else experiment_dir / "split_records"
    split_files = sorted(split_dir.glob(f"*_{args.dataset}_split.csv"))
    if not split_files:
        raise FileNotFoundError(f"No split records found for dataset={args.dataset}: {split_dir}")

    all_rows: List[pd.DataFrame] = []
    for sf in split_files:
        drug = _normalize_text(sf.name.split(f"_{args.dataset}_split.csv")[0]).upper()
        if not drug:
            continue
        novel_genes = _build_novel_gene_set(genegrid_csv, drug)
        one = _analyze_one_drug(
            experiment_dir=experiment_dir,
            data_root=data_root,
            drug=drug,
            dataset=args.dataset,
            split=args.split,
            who_rank_idx=who_rank_idx,
            novel_genes=novel_genes,
            analysis_dir=analysis_dir,
            split_records_dir=split_records_dir,
        )
        if not one.empty:
            all_rows.append(one)

    if not all_rows:
        empty = pd.DataFrame(
            columns=[
                "drug", "event_id", "gene_name", "site_label", "mutation_label", "event_type", "who_rank",
                "novel_gene_mutation", "mean_abs_importance", "mean_signed_importance", "n_total",
                "n_total_development", "n_total_external", "n_carrier", "n_carrier_development",
                "n_carrier_external", "cohort_replicated", "n_noncarrier", "res_rate_carrier",
                "res_rate_noncarrier", "risk_diff_unadjusted", "z_unadjusted",
                "lineage_specific_n_lineages", "lineage_specific_max_abs_rd", "lineage_specific_best_lineage",
                "lineage_specific_best_rd", "lineage_specific_best_z", "mh_strata", "mh_common_or", "mh_log_or", "mh_z",
                "direction", "lineage_confounded_flag", "lineage_specific_flag", "lineage_specific_label",
            ]
        )
        empty.to_csv(out_dir / "candidate_mutations_all.csv", index=False, encoding="utf-8-sig")
        empty.to_csv(out_dir / "candidate_mutations_significant.csv", index=False, encoding="utf-8-sig")
        print(f"[done] no candidate mutations found, wrote empty tables to {out_dir}")
        return

    result = pd.concat(all_rows, axis=0, ignore_index=True)
    result["direction"] = result.apply(
        lambda r: _derive_direction(r.get("risk_diff_unadjusted"), r.get("mh_log_or")),
        axis=1,
    )
    result["lineage_confounded_flag"] = result.apply(
        lambda r: _derive_lineage_confounded_flag(r.get("z_unadjusted"), r.get("mh_z")),
        axis=1,
    )
    result["lineage_specific_flag"] = result.apply(_derive_lineage_specific_flag, axis=1)
    result["lineage_specific_label"] = result["lineage_specific_flag"].map({1: "Yes", 0: "No"})

    result = result.sort_values(["drug", "novel_gene_mutation", "z_unadjusted", "mh_z"], ascending=[True, False, False, False]).reset_index(drop=True)

    all_path = out_dir / "candidate_mutations_all.csv"
    sig_path = out_dir / "candidate_mutations_significant.csv"
    result.to_csv(all_path, index=False, encoding="utf-8-sig")

    sig = result[_is_significant_like(result)].copy()
    sig.to_csv(sig_path, index=False, encoding="utf-8-sig")

    bubble_by_drug_path, bubble_main_path = _plot_candidate_gene_bubble(sig, out_dir)

    print(f"[done] wrote {all_path}")
    print(f"[done] wrote {sig_path}")
    if bubble_by_drug_path is not None:
        print(f"[done] wrote {bubble_by_drug_path}")
        print(f"[done] wrote {out_dir / 'candidate_gene_bubble_by_drug_summary.csv'}")
    if bubble_main_path is not None:
        print(f"[done] wrote {bubble_main_path}")
        print(f"[done] wrote {out_dir / 'candidate_gene_bubble_main_summary.csv'}")
    print(f"[info] total_candidates={len(result)}, significant_candidates={len(sig)}, drugs={result['drug'].nunique()}")


if __name__ == "__main__":
    main()

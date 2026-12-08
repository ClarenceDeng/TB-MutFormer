#!/usr/bin/env python3
"""Additional publication-style analyses for trained DR experiments.

This script reuses CSV outputs from code/analysis/analyze*.py and produces five
Nature Methods-style result sets:
1) WHO rank 1/2 top-K precision/recall.
2) Candidate importance vs population association.
3) Lineage confounding / lineage-specific diagnostic plots.
4) Drug-level explanation concentration.
5) Single-mutation-insufficient strain / combination-effect summaries.
"""

from __future__ import annotations

import argparse
import json
import math
import re
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple

import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
import numpy as np
import pandas as pd

from annotation_utils import resolve_canonical_gene_name

DEFAULT_WHO_CSV = Path(__file__).resolve().parents[2] / "data" / "WHO_mut.csv"
DRUG_ORDER = ["RIF", "INH", "EMB", "PZA", "SM", "AMK", "KAN", "CPM", "OFX", "MFX", "LFX", "BDQ", "CFZ", "DLM", "LZD", "PAS"]
EXCLUDED_PLOT_DRUGS = {"BDQ", "CFZ", "DLM", "LZD", "PAS"}
PLOT_DRUG_ORDER = [d for d in DRUG_ORDER if d not in EXCLUDED_PLOT_DRUGS]
NON_SPARSE_COMPARE_DRUGS = ["RIF", "INH", "EMB", "PZA", "SM", "AMK", "KAN", "CPM", "OFX", "MFX", "LFX", "ETO", "PTO"]
SPARSE_COMPARE_DRUGS = ["BDQ", "CFZ", "DLM", "LZD", "PAS"]
DISPLAY_DRUG_MAP = {
    "STM": "SM",
}
VARIANT_SPECS = [
    {
        "key": "noaf_fullaf",
        "dir": "noaf_fullaf",
        "label": "Full AF",
        "short": "Full AF",
        "color": "#2C3E50",
    },
    {
        "key": "noaf_afge75",
        "dir": "noaf_afge75",
        "label": "AF≥75%",
        "short": "AF≥75%",
        "color": "#D8A03D",
    },
]
PALETTE = {
    "blue": "#4C78A8",
    "blue_light": "#A8C5DA",
    "terracotta": "#C46A5A",
    "green": "#5A8F6B",
    "amber": "#D8A03D",
    "purple": "#7E6AAE",
    "gray": "#8C8C8C",
    "dark": "#2F2F2F",
}
CANDIDATE_CLASS_ORDER = [
    "WHO rank 1/2",
    "WHO rank 3/4/5",
    "Non-novel gene, non-WHO",
    "Novel gene",
]
CANDIDATE_CLASS_COLORS = {
    "WHO rank 1/2": "#2C3E50",
    "WHO rank 3/4/5": "#4C78A8",
    "Non-novel gene, non-WHO": "#A8C5DA",
    "Novel gene": "#C46A5A",
}


def _normalize_text(v: Any) -> str:
    if v is None:
        return ""
    try:
        if pd.isna(v):
            return ""
    except Exception:
        pass
    s = str(v).strip()
    if s.lower() in {"nan", "none", "null"}:
        return ""
    return s


def _norm_compact(v: Any) -> str:
    s = _normalize_text(v)
    s = re.sub(r"\s+", "", s)
    s = s.replace(":", "_")
    s = re.sub(r"(_p\.[A-Za-z]{3}\d+)\*$", r"\1Ter", s)
    return s


def _split_gene_site(label: Any) -> Tuple[str, str]:
    text = _normalize_text(label)
    if not text:
        return "", ""
    if ":" in text:
        gene, site = text.split(":", 1)
        return resolve_canonical_gene_name(_normalize_text(gene)), _normalize_text(site)
    if "_" in text:
        gene, site = text.split("_", 1)
        return resolve_canonical_gene_name(_normalize_text(gene)), _normalize_text(site)
    return "", text


def _site_aliases(site: Any) -> List[str]:
    text = _normalize_text(site)
    if not text:
        return []
    # Do not infer protein-level WHO hits from nucleotide-only labels.  A c.
    # label should match WHO c./n. entries exactly; true amino-acid changes
    # should be emitted upstream as p. labels before matching.
    return [text]


def _to_numeric(s: Any) -> pd.Series:
    return pd.to_numeric(s, errors="coerce")


def _finite_df(df: pd.DataFrame, cols: Sequence[str]) -> pd.DataFrame:
    out = df.copy()
    mask = pd.Series(True, index=out.index)
    for c in cols:
        mask &= np.isfinite(pd.to_numeric(out[c], errors="coerce"))
    return out[mask].copy()


def _filter_plot_drugs(df: pd.DataFrame) -> pd.DataFrame:
    if df is None or df.empty or "drug" not in df.columns:
        return df.copy() if df is not None else pd.DataFrame()
    out = df.copy()
    out["drug"] = out["drug"].astype(str).str.upper()
    return out[~out["drug"].isin(EXCLUDED_PLOT_DRUGS)].copy()


def _format_gene_prefixed_label(row: Any, *, site_col: str = "site_label", gene_col: str = "gene_name", mutation_col: str = "mutation_label") -> str:
    getter = row.get if hasattr(row, "get") else lambda key, default="": getattr(row, key, default)
    gene = _normalize_text(getter(gene_col, "")) or _normalize_text(getter("who_gene", ""))
    site = _normalize_text(getter(site_col, ""))
    mut = _normalize_text(getter(mutation_col, "")) or _normalize_text(getter("who_mutation", ""))
    label = site or mut
    if label and ":" in label:
        maybe_gene, rest = label.split(":", 1)
        if not gene:
            gene = maybe_gene
        label = rest
    label = label or site or mut or gene
    label = label.replace(":", "_")
    if gene and label and not label.startswith(f"{gene}_"):
        return f"{gene}_{label}"
    return label or gene


def _mutation_pair_display_label(row: Any) -> str:
    getter = row.get if hasattr(row, "get") else lambda key, default="": getattr(row, key, default)
    left = _format_gene_prefixed_label({
        "gene_name": getter("gene_name_1", ""),
        "site_label": getter("site_label_1", ""),
        "mutation_label": getter("mutation_label_1", ""),
    })
    right = _format_gene_prefixed_label({
        "gene_name": getter("gene_name_2", ""),
        "site_label": getter("site_label_2", ""),
        "mutation_label": getter("mutation_label_2", ""),
    })
    if left and right:
        return f"{left} + {right}"
    fallback = _normalize_text(getter("pair_label", ""))
    if fallback:
        return fallback.replace(":", "_")
    return left or right


def _drug_sort_key(drug: Any) -> Tuple[int, str]:
    raw = str(drug).upper()
    d = DISPLAY_DRUG_MAP.get(raw, raw)
    return (DRUG_ORDER.index(d) if d in DRUG_ORDER else 999, d)


def _display_drug(drug: Any) -> str:
    return DISPLAY_DRUG_MAP.get(str(drug).upper(), str(drug).upper())


def _apply_nature_methods_style() -> None:
    plt.rcParams.update({
        "figure.facecolor": "white",
        "axes.facecolor": "white",
        "axes.edgecolor": "#222222",
        "axes.linewidth": 0.9,
        "axes.grid": False,
        "grid.color": "#D6D6D6",
        "grid.linewidth": 0.55,
        "grid.alpha": 0.55,
        "font.family": "DejaVu Sans",
        "font.size": 9.5,
        "xtick.color": "#222222",
        "ytick.color": "#222222",
        "xtick.major.width": 0.8,
        "ytick.major.width": 0.8,
        "legend.frameon": True,
        "legend.framealpha": 0.92,
    })


def _clean_axes(ax: plt.Axes, grid: str = "y") -> None:
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    if grid:
        ax.grid(True, axis=grid, linestyle="--", linewidth=0.55, alpha=0.35, zorder=0)


def _save_figure(fig: plt.Figure, base_path: Path, dpi: int = 320) -> List[str]:
    base_path.parent.mkdir(parents=True, exist_ok=True)
    png = base_path.with_suffix(".png")
    pdf = base_path.with_suffix(".pdf")
    fig.savefig(png, dpi=dpi, bbox_inches="tight")
    fig.savefig(pdf, bbox_inches="tight")
    plt.close(fig)
    return [str(png), str(pdf)]


def _parse_top_k(text: str) -> List[int]:
    vals = []
    for token in str(text).split(","):
        token = token.strip()
        if token:
            vals.append(max(1, int(token)))
    return sorted(set(vals)) or [10, 20, 50]


def _read_csv_if_exists(path: Path) -> Optional[pd.DataFrame]:
    if not path.is_file():
        return None
    return pd.read_csv(path, low_memory=False)


def _collect_drug_tables(experiment_dir: Path, dataset: str, split: str, filename: str, root_name: str = "analysis") -> pd.DataFrame:
    root = experiment_dir / root_name
    rows = []
    if not root.is_dir():
        return pd.DataFrame()
    for drug_dir in sorted([p for p in root.iterdir() if p.is_dir()], key=lambda p: _drug_sort_key(p.name)):
        if drug_dir.name.upper() in EXCLUDED_PLOT_DRUGS:
            continue
        path = drug_dir / f"{dataset}_{split}" / filename
        if not path.is_file():
            continue
        df = pd.read_csv(path, low_memory=False)
        if df.empty:
            continue
        df = df.copy()
        df["drug"] = drug_dir.name.upper()
        df["source_file"] = str(path)
        rows.append(df)
    return pd.concat(rows, ignore_index=True) if rows else pd.DataFrame()


def _candidate_variant_keys(row: pd.Series) -> List[str]:
    gene = resolve_canonical_gene_name(_normalize_text(row.get("gene_name") or row.get("who_gene")))
    site = _normalize_text(row.get("site_label"))
    mut = _normalize_text(row.get("mutation_label") or row.get("who_mutation"))
    event = _normalize_text(row.get("event_key") or row.get("mutation_key"))
    site_gene, site_body = _split_gene_site(site)
    if not gene and site_gene:
        gene = site_gene
    vals = []
    for raw in [event, site, mut, f"{gene}:{mut}" if gene and mut else "", f"{gene}:{site_body}" if gene and site_body else "", f"{gene}:{site}" if gene and site and ":" not in site else "", f"{gene}_{mut}" if gene and mut else "", f"{gene}_{site_body}" if gene and site_body else "", f"{gene}_{site}" if gene and site else ""]:
        if not raw:
            continue
        if "||" in raw:
            vals.extend([p for p in raw.split("||") if p])
        vals.append(raw)
    for alias in _site_aliases(site_body or site):
        vals.extend([alias, f"{gene}:{alias}" if gene else "", f"{gene}_{alias}" if gene else ""])
    keys, seen = [], set()
    for v in vals:
        k = _norm_compact(v)
        if k and k.lower() not in {"wt", "ref", "."} and k not in seen:
            seen.add(k); keys.append(k)
    return keys


def _build_who_rank_index(who_csv: Path, ranks_keep: Optional[Sequence[int]] = None) -> Tuple[Dict[str, Dict[str, int]], Dict[Tuple[str, str, str], int]]:
    who = pd.read_csv(who_csv, low_memory=False)
    who["drug"] = who["drug"].astype(str).str.strip().str.upper()
    who["drug"] = who["drug"].replace({"MXF": "MFX"})
    who["mut_rank"] = _to_numeric(who.get("mut_rank"))
    if ranks_keep is not None:
        who = who[who["mut_rank"].isin(list(ranks_keep))].copy()
    variant_idx: Dict[str, Dict[str, int]] = {}
    triple_idx: Dict[Tuple[str, str, str], int] = {}
    for r in who.itertuples(index=False):
        drug = _normalize_text(getattr(r, "drug", "")).upper()
        gene = _normalize_text(getattr(r, "gene", ""))
        mut = _normalize_text(getattr(r, "mutation", ""))
        try:
            rank = int(getattr(r, "mut_rank"))
        except Exception:
            continue
        if not drug or not gene or not mut:
            continue
        triple_idx[(drug, gene, mut)] = rank
        candidates = [getattr(r, "variant", ""), f"{gene}:{mut}", f"{gene}_{mut}"]
        for c in candidates:
            key = _norm_compact(c)
            if key:
                variant_idx.setdefault(drug, {})[key] = rank
        for alias in _site_aliases(mut):
            variant_idx.setdefault(drug, {})[_norm_compact(f"{gene}:{alias}")] = rank
            variant_idx.setdefault(drug, {})[_norm_compact(f"{gene}_{alias}")] = rank
    return variant_idx, triple_idx


def _build_who_rank12_index(who_csv: Path) -> Tuple[Dict[str, Dict[str, int]], Dict[Tuple[str, str, str], int]]:
    return _build_who_rank_index(who_csv, ranks_keep=[1, 2])


def _who_rank_for_row(row: pd.Series, variant_idx: Dict[str, Dict[str, int]], triple_idx: Dict[Tuple[str, str, str], int]) -> Tuple[float, str]:
    drug = _normalize_text(row.get("drug")).upper()
    gene = resolve_canonical_gene_name(_normalize_text(row.get("gene_name") or row.get("who_gene")))
    for key in _candidate_variant_keys(row):
        if key in variant_idx.get(drug, {}):
            return float(variant_idx[drug][key]), key
    site = _normalize_text(row.get("site_label"))
    site_gene, site_body = _split_gene_site(site)
    if not gene and site_gene:
        gene = site_gene
    candidates = [site_body, _normalize_text(row.get("mutation_label") or row.get("who_mutation"))]
    for alias in _site_aliases(site_body):
        candidates.append(alias)
    for who_mut in candidates:
        if (drug, gene, who_mut) in triple_idx:
            return float(triple_idx[(drug, gene, who_mut)]), f"{gene}:{who_mut}"
    return float("nan"), ""


def analyze_who_topk(experiment_dir: Path, dataset: str, split: str, who_csv: Path, top_k: Sequence[int], out_dir: Path, analysis_root: Optional[Path] = None) -> Dict[str, Any]:
    mut = _collect_drug_tables(
        experiment_dir, dataset, split, "mutation_importance.csv",
        root_name=str(analysis_root) if analysis_root is not None else "analysis",
    )
    if mut.empty:
        raise FileNotFoundError("No mutation_importance.csv files found")
    variant_idx, triple_idx = _build_who_rank12_index(who_csv)
    mut = mut.copy()
    mut["mean_abs_importance"] = _to_numeric(mut.get("mean_abs_importance", mut.get("mean_signed_importance"))).abs()
    ranks, matched_keys = [], []
    for _, row in mut.iterrows():
        rank, hit_key = _who_rank_for_row(row, variant_idx, triple_idx)
        ranks.append(rank); matched_keys.append(hit_key)
    mut["who_rank12"] = ranks
    mut["who_rank12_matched"] = pd.notna(mut["who_rank12"])
    mut["who_match_key"] = matched_keys
    mut = mut[np.isfinite(mut["mean_abs_importance"])].copy()

    metrics, hits = [], []
    for drug, g in mut.groupby("drug"):
        g = g.sort_values("mean_abs_importance", ascending=False).reset_index(drop=True)
        observed = int(g["who_rank12_matched"].sum())
        for k in top_k:
            top = g.head(k).copy()
            n_hit = int(top["who_rank12_matched"].sum())
            denom = max(1, len(top))
            recall = (n_hit / observed) if observed > 0 else np.nan
            metrics.append({"drug": drug, "k": int(k), "precision": n_hit / denom, "recall": recall, "n_top": len(top), "n_topk_who_rank12": n_hit, "n_who_rank12_observed": observed})
            hit = top[top["who_rank12_matched"]].copy()
            if not hit.empty:
                hit["k"] = int(k); hit["rank_in_importance"] = hit.index + 1; hits.append(hit)
    metrics_df = pd.DataFrame(metrics).sort_values(["drug", "k"], key=lambda s: s.map(_drug_sort_key) if s.name == "drug" else s)
    hits_df = pd.concat(hits, ignore_index=True) if hits else pd.DataFrame()
    metrics_path = out_dir / "who_topk_metrics.csv"; hits_path = out_dir / "who_topk_hits.csv"
    metrics_df.to_csv(metrics_path, index=False, encoding="utf-8-sig")
    hits_df.to_csv(hits_path, index=False, encoding="utf-8-sig")
    figs = []
    if not metrics_df.empty:
        drugs = sorted(metrics_df["drug"].unique(), key=_drug_sort_key)
        cols = [f"Precision@{k}" for k in top_k] + [f"Recall@{k}" for k in top_k]
        mat = pd.DataFrame(index=drugs, columns=cols, dtype=float)
        for r in metrics_df.itertuples(index=False):
            mat.loc[r.drug, f"Precision@{int(r.k)}"] = r.precision
            mat.loc[r.drug, f"Recall@{int(r.k)}"] = r.recall
        _apply_nature_methods_style()
        fig, ax = plt.subplots(figsize=(max(7.0, 0.75 * len(cols)), max(4.2, 0.35 * len(drugs) + 1.4)))
        im = ax.imshow(mat.fillna(0).to_numpy(dtype=float), cmap="Blues", vmin=0, vmax=1, aspect="auto")
        ax.set_xticks(range(len(cols))); ax.set_xticklabels(cols, rotation=45, ha="right")
        ax.set_yticks(range(len(drugs))); ax.set_yticklabels(drugs)
        for i in range(len(drugs)):
            for j in range(len(cols)):
                v = mat.iloc[i, j]
                ax.text(j, i, "" if pd.isna(v) else f"{v:.2f}", ha="center", va="center", fontsize=7.5, color="#111111" if (pd.isna(v) or v < 0.65) else "white")
        cbar = fig.colorbar(im, ax=ax, fraction=0.025, pad=0.02); cbar.set_label("Fraction")
        ax.set_title("WHO rank 1/2 recovery among top-ranked mutations", fontsize=12, fontweight="bold")
        fig.tight_layout()
        figs = _save_figure(fig, out_dir / "who_topk_precision_recall_heatmap")
    return {"rows": len(metrics_df), "outputs": [str(metrics_path), str(hits_path), *figs]}


def _spearman(x: Sequence[float], y: Sequence[float]) -> float:
    df = pd.DataFrame({"x": x, "y": y}).dropna()
    if len(df) < 3 or df["x"].nunique() < 2 or df["y"].nunique() < 2:
        return float("nan")
    return float(df["x"].rank().corr(df["y"].rank()))


def _size_scale(vals: pd.Series, low: float = 24, high: float = 220) -> np.ndarray:
    arr = pd.to_numeric(vals, errors="coerce").fillna(0).to_numpy(dtype=float)
    if arr.size == 0:
        return arr
    mn, mx = float(np.nanmin(arr)), float(np.nanmax(arr))
    if not np.isfinite(mx) or mx <= mn:
        return np.full_like(arr, (low + high) / 2)
    return low + (high - low) * (arr - mn) / (mx - mn)


def _draw_faceted_scatter(df: pd.DataFrame, out_base: Path, *, x: str, y: str, title: str, xlabel: str, ylabel: str, color_col: str, color_map: Dict[str, str], size_col: str = "n_carrier", label_col: str = "site_label", ref_lines: bool = False, label_novel_upper_right: bool = False) -> List[str]:
    df = _filter_plot_drugs(df)
    drugs = sorted(df["drug"].dropna().astype(str).unique(), key=_drug_sort_key)
    if not drugs:
        return []
    ncols = 3 if len(drugs) > 4 else 2
    nrows = int(math.ceil(len(drugs) / ncols))
    _apply_nature_methods_style()
    fig, axes = plt.subplots(nrows, ncols, figsize=(3.45 * ncols, 2.9 * nrows), squeeze=False)
    axes_flat = axes.flatten()
    for ax in axes_flat[len(drugs):]: ax.set_visible(False)
    for ax, drug in zip(axes_flat, drugs, strict=False):
        sub = _finite_df(df[df["drug"].astype(str) == drug].copy(), [x, y])
        if sub.empty:
            ax.set_visible(False); continue
        for cls in CANDIDATE_CLASS_ORDER if color_col == "candidate_class" else sorted(sub[color_col].dropna().astype(str).unique()):
            g = sub[sub[color_col].astype(str) == str(cls)]
            if g.empty:
                continue
            cls_s = str(cls)
            ax.scatter(g[x], g[y], s=_size_scale(g.get(size_col, pd.Series(1, index=g.index))), color=color_map.get(cls_s, PALETTE["gray"]), edgecolors="#2F2F2F", linewidths=0.35, alpha=0.78, label=cls_s, zorder=3)
        if ref_lines:
            for val in (-2, 2):
                ax.axhline(val, color="#9A9A9A", linestyle="--", linewidth=0.75, zorder=1)
                ax.axvline(val, color="#9A9A9A", linestyle="--", linewidth=0.75, zorder=1)
        if label_novel_upper_right:
            novel = sub[sub[color_col].astype(str).eq("Novel gene")].copy()
            label_source = novel if not novel.empty else sub.copy()
            if not label_source.empty:
                x_max = float(label_source[x].max()) if np.isfinite(label_source[x]).any() else 1.0
                y_max = float(label_source[y].max()) if np.isfinite(label_source[y]).any() else 1.0
                x_scale = x_max if x_max > 0 else 1.0
                y_scale = y_max if y_max > 0 else 1.0
                label_source = label_source.assign(score=(label_source[x] / x_scale) + (label_source[y] / y_scale))
                top = label_source.sort_values("score", ascending=False).head(3)
            else:
                top = label_source
        else:
            top = sub.assign(score=(sub[x].abs() if x.startswith("z") else sub[x]) * sub[y].abs()).sort_values("score", ascending=False).head(3)
        for _, r in top.iterrows():
            lab = _format_gene_prefixed_label(r, site_col=label_col)
            if lab:
                ax.text(float(r[x]), float(r[y]), lab, fontsize=6.5, ha="left", va="bottom", color="#222222")
        ax.set_title(_display_drug(drug), fontsize=10.5, fontweight="bold")
        ax.set_xlabel(xlabel, fontsize=8.7); ax.set_ylabel(ylabel, fontsize=8.7)
        ax.tick_params(labelsize=7.5); _clean_axes(ax, grid="both")
    handles, labels = axes_flat[0].get_legend_handles_labels()
    if color_col == "candidate_class":
        labels = [lab for lab in CANDIDATE_CLASS_ORDER if lab in set(df[color_col].astype(str))]
        handles = [
            Line2D([0], [0], marker="o", color="w", markerfacecolor=color_map.get(lab, PALETTE["gray"]), markeredgecolor="#2F2F2F", label=lab, markersize=6)
            for lab in labels
        ]
    if handles:
        fig.legend(handles, labels, loc="upper center", bbox_to_anchor=(0.5, 0.02), ncol=min(4, len(labels)), fontsize=8)
    fig.suptitle(title, fontsize=12.5, fontweight="bold", y=0.995)
    fig.tight_layout(rect=[0, 0.045, 1, 0.965])
    return _save_figure(fig, out_base)


def _who_rank_class_for_candidates(df: pd.DataFrame, who_csv: Path) -> pd.DataFrame:
    variant_idx, triple_idx = _build_who_rank_index(who_csv, ranks_keep=[1, 2, 3, 4, 5])
    ranks, keys = [], []
    for _, row in df.iterrows():
        rank, key = _who_rank_for_row(row, variant_idx, triple_idx)
        ranks.append(rank); keys.append(key)
    out = df.copy()
    out["who_rank_any"] = ranks
    out["who_match_key"] = keys
    novel_gene = _to_numeric(out.get("novel_gene_mutation")).fillna(0).astype(int) == 1
    out["candidate_class"] = "Non-novel gene, non-WHO"
    out.loc[novel_gene, "candidate_class"] = "Novel gene"
    rank_num = _to_numeric(out["who_rank_any"])
    out.loc[rank_num.isin([3, 4, 5]), "candidate_class"] = "WHO rank 3/4/5"
    out.loc[rank_num.isin([1, 2]), "candidate_class"] = "WHO rank 1/2"
    out["candidate_class"] = pd.Categorical(out["candidate_class"], categories=CANDIDATE_CLASS_ORDER, ordered=True)
    return out


def analyze_candidate_association(experiment_dir: Path, out_dir: Path, who_csv: Path, noval_root: Optional[Path] = None) -> Dict[str, Any]:
    root = noval_root if noval_root is not None else experiment_dir / "analyze_noval"
    path = root / "candidate_mutations_all.csv"
    df = _read_csv_if_exists(path)
    if df is None or df.empty:
        raise FileNotFoundError(f"Missing or empty {path}")
    df = df.copy(); df["drug"] = df["drug"].astype(str).str.upper()
    df = _filter_plot_drugs(df)
    df["mean_abs_importance"] = _to_numeric(df.get("mean_abs_importance"))
    df["resistant_mean_abs_importance"] = _to_numeric(df.get("resistant_mean_abs_importance", np.nan))
    df["x_importance"] = df["resistant_mean_abs_importance"]
    df.loc[~np.isfinite(df["x_importance"]), "x_importance"] = df.loc[~np.isfinite(df["x_importance"]), "mean_abs_importance"]
    df["mh_z_abs"] = _to_numeric(df.get("mh_z")).abs(); df["z_unadjusted_abs"] = _to_numeric(df.get("z_unadjusted")).abs()
    df["association_strength"] = df["mh_z_abs"]
    df.loc[~np.isfinite(df["association_strength"]), "association_strength"] = df.loc[~np.isfinite(df["association_strength"]), "z_unadjusted_abs"]
    df = _who_rank_class_for_candidates(df, who_csv)
    out = _finite_df(df, ["x_importance", "association_strength"])
    out_path = out_dir / "candidate_importance_association.csv"; out.to_csv(out_path, index=False, encoding="utf-8-sig")
    sp_rows = [{"drug": "ALL", "n": len(out), "spearman_r": _spearman(out["x_importance"], out["association_strength"])}]
    for drug, g in out.groupby("drug"):
        sp_rows.append({"drug": drug, "n": len(g), "spearman_r": _spearman(g["x_importance"], g["association_strength"])})
    sp = pd.DataFrame(sp_rows); sp_path = out_dir / "candidate_importance_association_spearman.csv"; sp.to_csv(sp_path, index=False, encoding="utf-8-sig")
    figs = _draw_faceted_scatter(out, out_dir / "candidate_importance_vs_association", x="x_importance", y="association_strength", title="Model importance vs population association for candidate mutations", xlabel="Mean absolute importance in resistant strains", ylabel="Lineage-stratified evidence |z|", color_col="candidate_class", color_map=CANDIDATE_CLASS_COLORS, label_novel_upper_right=True)
    return {"rows": len(out), "outputs": [str(out_path), str(sp_path), *figs]}


def analyze_lineage_diagnostic(experiment_dir: Path, out_dir: Path, noval_root: Optional[Path] = None) -> Dict[str, Any]:
    root = noval_root if noval_root is not None else experiment_dir / "analyze_noval"
    path = root / "candidate_mutations_all.csv"
    df = _read_csv_if_exists(path)
    if df is None or df.empty:
        raise FileNotFoundError(f"Missing or empty {path}")
    df = df.copy(); df["drug"] = df["drug"].astype(str).str.upper()
    df = _filter_plot_drugs(df)
    df["z_unadjusted"] = _to_numeric(df.get("z_unadjusted")); df["mh_z"] = _to_numeric(df.get("mh_z"))
    lin_spec = _to_numeric(df.get("lineage_specific_flag")).fillna(0).astype(int) == 1
    lin_conf = _to_numeric(df.get("lineage_confounded_flag")).fillna(0).astype(int) == 1
    adjusted = df["mh_z"].abs() >= 2
    df["lineage_class"] = "weak/other"
    df.loc[adjusted, "lineage_class"] = "lineage-stratified"
    df.loc[lin_conf, "lineage_class"] = "lineage-confounded"
    df.loc[lin_spec, "lineage_class"] = "lineage-specific"
    out = _finite_df(df, ["z_unadjusted", "mh_z"])
    out_path = out_dir / "lineage_diagnostic_candidates.csv"; out.to_csv(out_path, index=False, encoding="utf-8-sig")
    summary = out.groupby(["drug", "lineage_class"], as_index=False).size().rename(columns={"size": "n"})
    totals = summary.groupby("drug")["n"].transform("sum"); summary["fraction"] = summary["n"] / totals
    summary_path = out_dir / "lineage_diagnostic_summary.csv"; summary.to_csv(summary_path, index=False, encoding="utf-8-sig")
    cmap = {"lineage-stratified": PALETTE["green"], "lineage-confounded": PALETTE["terracotta"], "lineage-specific": PALETTE["purple"], "weak/other": PALETTE["gray"]}
    figs = _draw_faceted_scatter(out, out_dir / "lineage_unadjusted_vs_adjusted_z", x="z_unadjusted", y="mh_z", title="Lineage diagnostic for candidate mutation associations", xlabel="Unadjusted z", ylabel="Lineage-stratified MH z", color_col="lineage_class", color_map=cmap, ref_lines=True)
    return {"rows": len(out), "outputs": [str(out_path), str(summary_path), *figs]}


def _load_variant_metric_rows(base_dir: Path, dataset: str, split: str, drug_subset: Sequence[str]) -> pd.DataFrame:
    rows: List[Dict[str, Any]] = []
    wanted = {str(d).upper() for d in drug_subset}
    for spec in VARIANT_SPECS:
        metrics_dir = base_dir / str(spec["dir"]) / "metrics"
        if not metrics_dir.is_dir():
            continue
        for csv_path in sorted(metrics_dir.glob("*.csv"), key=lambda p: _drug_sort_key(p.stem.upper())):
            drug = csv_path.stem.upper()
            if wanted and drug not in wanted:
                continue
            df = pd.read_csv(csv_path, low_memory=False)
            if df.empty or "split" not in df.columns:
                continue
            sub = df[df["split"].astype(str).str.lower() == str(split).lower()].copy()
            if sub.empty:
                continue
            sub = sub.iloc[-1:].copy()
            sub["drug"] = drug
            sub["dataset"] = dataset
            sub["variant_key"] = str(spec["key"])
            sub["variant_label"] = str(spec["label"])
            sub["variant_short"] = str(spec["short"])
            sub["variant_color"] = str(spec["color"])
            sub["source_file"] = str(csv_path)
            rows.append(sub.iloc[0].to_dict())
    return pd.DataFrame(rows)


def _variant_label_map(field: str = "label") -> Dict[str, str]:
    mapping: Dict[str, str] = {}
    for spec in VARIANT_SPECS:
        mapping[str(spec["key"])] = str(spec["label"] if field == "label" else spec["short"])
    return mapping


def _variant_color_map() -> Dict[str, str]:
    return {str(spec["key"]): str(spec["color"]) for spec in VARIANT_SPECS}


def _metric_with_ci_text(row: pd.Series, metric: str) -> str:
    val = pd.to_numeric(row.get(metric), errors="coerce")
    lo = pd.to_numeric(row.get(f"{metric}_ci_low"), errors="coerce")
    hi = pd.to_numeric(row.get(f"{metric}_ci_high"), errors="coerce")
    if pd.notna(val) and pd.notna(lo) and pd.notna(hi):
        return f"{float(val):.3f} ({float(lo):.3f}-{float(hi):.3f})"
    if pd.notna(val):
        return f"{float(val):.3f}"
    return ""


def analyze_variant_performance_comparison(base_dir: Path, dataset: str, split: str, out_dir: Path) -> Dict[str, Any]:
    non_sparse = _load_variant_metric_rows(base_dir, dataset, split, NON_SPARSE_COMPARE_DRUGS)
    sparse = _load_variant_metric_rows(base_dir, dataset, split, SPARSE_COMPARE_DRUGS)
    if non_sparse.empty:
        raise FileNotFoundError("No matched variant metric CSVs were found for the non-sparse drug set")

    for df in (non_sparse, sparse):
        if df.empty:
            continue
        for metric in ("auroc", "f1", "acc", "rec", "spe", "npv", "loss"):
            if metric in df.columns:
                df[metric] = _to_numeric(df[metric])

    summary_rows: List[Dict[str, Any]] = []
    for spec in VARIANT_SPECS:
        key = str(spec["key"])
        sub = non_sparse[non_sparse["variant_key"].astype(str) == key].copy()
        if sub.empty:
            continue
        summary_rows.append({
            "variant_key": key,
            "variant_label": spec["label"],
            "variant_short": spec["short"],
            "n_drugs": int(sub["drug"].nunique()),
            "mean_auroc": float(sub["auroc"].mean()) if "auroc" in sub.columns else np.nan,
            "auroc_min": float(sub["auroc"].min()) if "auroc" in sub.columns else np.nan,
            "auroc_max": float(sub["auroc"].max()) if "auroc" in sub.columns else np.nan,
            "mean_f1": float(sub["f1"].mean()) if "f1" in sub.columns else np.nan,
            "f1_min": float(sub["f1"].min()) if "f1" in sub.columns else np.nan,
            "f1_max": float(sub["f1"].max()) if "f1" in sub.columns else np.nan,
            "mean_rec": float(sub["rec"].mean()) if "rec" in sub.columns else np.nan,
            "mean_spe": float(sub["spe"].mean()) if "spe" in sub.columns else np.nan,
            "n_best_auroc": int((non_sparse.groupby("drug")["auroc"].transform("max") == non_sparse["auroc"]).loc[sub.index].sum()) if "auroc" in non_sparse.columns else 0,
        })
    summary_df = pd.DataFrame(summary_rows)

    best_rows: List[Dict[str, Any]] = []
    if "auroc" in non_sparse.columns:
        for drug, g in non_sparse.groupby("drug"):
            g = g.sort_values(["auroc", "f1"], ascending=[False, False]).reset_index(drop=True)
            best = g.iloc[0]
            best_rows.append({
                "drug": drug,
                "best_variant_key": best["variant_key"],
                "best_variant_short": best["variant_short"],
                "best_variant_label": best["variant_label"],
                "best_auroc": float(best["auroc"]),
            })
    best_df = pd.DataFrame(best_rows)

    non_sparse_out = non_sparse.copy()
    if not non_sparse_out.empty:
        non_sparse_out["auroc_with_ci"] = non_sparse_out.apply(lambda r: _metric_with_ci_text(r, "auroc"), axis=1)
        non_sparse_out["f1_with_ci"] = non_sparse_out.apply(lambda r: _metric_with_ci_text(r, "f1"), axis=1)
    sparse_out = sparse.copy()
    if not sparse_out.empty:
        sparse_out["auroc_with_ci"] = sparse_out.apply(lambda r: _metric_with_ci_text(r, "auroc"), axis=1)
        sparse_out["f1_with_ci"] = sparse_out.apply(lambda r: _metric_with_ci_text(r, "f1"), axis=1)

    non_sparse_path = out_dir / "variant_performance_non_sparse.csv"
    sparse_path = out_dir / "variant_performance_sparse.csv"
    summary_path = out_dir / "variant_performance_summary.csv"
    best_path = out_dir / "variant_best_auroc_by_drug.csv"
    non_sparse_out.to_csv(non_sparse_path, index=False, encoding="utf-8-sig")
    sparse_out.to_csv(sparse_path, index=False, encoding="utf-8-sig")
    summary_df.to_csv(summary_path, index=False, encoding="utf-8-sig")
    best_df.to_csv(best_path, index=False, encoding="utf-8-sig")

    label_map = _variant_label_map("label")
    short_map = _variant_label_map("short")
    color_map = _variant_color_map()
    figs: List[str] = []

    if not non_sparse.empty:
        _apply_nature_methods_style()
        fig = plt.figure(figsize=(12.4, 7.8))
        gs = fig.add_gridspec(2, 2, width_ratios=[1.0, 1.0], height_ratios=[1.0, 1.0], hspace=0.34, wspace=0.30)
        axB = fig.add_subplot(gs[0, 0])
        axC = fig.add_subplot(gs[0, 1])
        axD = fig.add_subplot(gs[1, :])

        key_handles = [
            Line2D([0], [0], marker="s", linestyle="", markersize=9, markerfacecolor=str(spec["color"]), markeredgecolor=str(spec["color"]), label=str(spec["short"]))
            for spec in VARIANT_SPECS
        ]
        fig.legend(handles=key_handles, loc="upper center", bbox_to_anchor=(0.5, 0.995), ncol=2, frameon=False, fontsize=9)

        mean_df = summary_df.copy().sort_values("variant_key", key=lambda s: s.map({spec['key']: i for i, spec in enumerate(VARIANT_SPECS)}))

        x = np.arange(len(mean_df))
        colors = [color_map[str(k)] for k in mean_df["variant_key"]]
        auroc_mean = mean_df["mean_auroc"].to_numpy(dtype=float)
        auroc_low = auroc_mean - mean_df["auroc_min"].to_numpy(dtype=float)
        auroc_high = mean_df["auroc_max"].to_numpy(dtype=float) - auroc_mean
        axB.bar(x, auroc_mean, color=colors, edgecolor="#2F2F2F", linewidth=0.45, zorder=2)
        axB.errorbar(x, auroc_mean, yerr=np.vstack([auroc_low, auroc_high]), fmt="none", ecolor="#2F2F2F", elinewidth=1.0, capsize=4, zorder=3)
        axB.set_xticks(x)
        axB.set_xticklabels([short_map[str(k)] for k in mean_df["variant_key"]], rotation=20, ha="right")
        axB.set_ylabel("Mean AUROC")
        axB.set_ylim(0.88, max(0.99, float(mean_df["auroc_max"].max()) + 0.01))
        axB.set_title("A | Mean AUROC", loc="left", fontsize=12, fontweight="bold")
        _clean_axes(axB)

        f1_mean = mean_df["mean_f1"].to_numpy(dtype=float)
        f1_low = f1_mean - mean_df["f1_min"].to_numpy(dtype=float)
        f1_high = mean_df["f1_max"].to_numpy(dtype=float) - f1_mean
        axC.bar(x, f1_mean, color=colors, edgecolor="#2F2F2F", linewidth=0.45, zorder=2)
        axC.errorbar(x, f1_mean, yerr=np.vstack([f1_low, f1_high]), fmt="none", ecolor="#2F2F2F", elinewidth=1.0, capsize=4, zorder=3)
        axC.set_xticks(x)
        axC.set_xticklabels([short_map[str(k)] for k in mean_df["variant_key"]], rotation=20, ha="right")
        axC.set_ylabel("Mean F1")
        axC.set_ylim(0.68, max(0.86, float(mean_df["f1_max"].max()) + 0.02))
        axC.set_title("B | Mean F1", loc="left", fontsize=12, fontweight="bold")
        _clean_axes(axC)

        drug_order = [d for d in NON_SPARSE_COMPARE_DRUGS if d in set(non_sparse["drug"].astype(str))]
        dplot = non_sparse.copy()
        dplot["drug"] = pd.Categorical(dplot["drug"], categories=drug_order, ordered=True)
        xpos = {spec["key"]: i for i, spec in enumerate(VARIANT_SPECS)}
        for i, drug in enumerate(drug_order):
            g = dplot[dplot["drug"] == drug].copy()
            for _, row in g.iterrows():
                key = str(row["variant_key"])
                xx = xpos[key]
                yy = float(row["auroc"])
                axD.scatter(xx, i, s=55, color=color_map[key], edgecolors="#1f1f1f", linewidths=0.35, zorder=3)
                best = g["auroc"].max()
                if abs(yy - best) < 1e-12:
                    axD.scatter(xx, i, s=180, facecolors="none", edgecolors="#111111", linewidths=1.0, zorder=4)
        axD.set_xticks(range(len(VARIANT_SPECS)))
        axD.set_xticklabels([str(spec["short"]) for spec in VARIANT_SPECS], rotation=20, ha="right")
        axD.set_yticks(range(len(drug_order)))
        axD.set_yticklabels([_display_drug(drug) for drug in drug_order])
        axD.set_title("C | Best AUROC by drug", loc="left", fontsize=12, fontweight="bold")
        axD.set_xlabel("Setting")
        axD.set_ylabel("Drug")
        _clean_axes(axD, grid="x")

        fig.tight_layout(rect=[0, 0, 1, 0.93])
        figs.extend(_save_figure(fig, out_dir / "variant_performance_main_panels"))

    if not sparse.empty:
        _apply_nature_methods_style()
        fig, axes = plt.subplots(1, 2, figsize=(10.4, 4.2), squeeze=False)
        ax1, ax2 = axes[0]
        sparse_summary = []
        for spec in VARIANT_SPECS:
            key = str(spec["key"])
            sub = sparse[sparse["variant_key"].astype(str) == key].copy()
            if sub.empty:
                continue
            sparse_summary.append({
                "variant_key": key,
                "variant_short": spec["short"],
                "mean_auroc": float(sub["auroc"].mean()) if "auroc" in sub.columns else np.nan,
                "mean_f1": float(sub["f1"].mean()) if "f1" in sub.columns else np.nan,
            })
        sparse_summary_df = pd.DataFrame(sparse_summary).sort_values("variant_key", key=lambda s: s.map({spec['key']: i for i, spec in enumerate(VARIANT_SPECS)}))
        x = np.arange(len(sparse_summary_df))
        colors = [color_map[str(k)] for k in sparse_summary_df["variant_key"]]
        ax1.bar(x, sparse_summary_df["mean_auroc"], color=colors, edgecolor="#2F2F2F", linewidth=0.45)
        ax1.set_xticks(x)
        ax1.set_xticklabels([short_map[str(k)] for k in sparse_summary_df["variant_key"]], rotation=20, ha="right")
        ax1.set_ylabel("Mean AUROC")
        ax1.set_ylim(0.60, max(0.82, float(sparse_summary_df["mean_auroc"].max()) + 0.02))
        ax1.set_title("A | Mean AUROC", fontsize=11.5, fontweight="bold")
        _clean_axes(ax1)

        ax2.bar(x, sparse_summary_df["mean_f1"], color=colors, edgecolor="#2F2F2F", linewidth=0.45)
        ax2.set_xticks(x)
        ax2.set_xticklabels([short_map[str(k)] for k in sparse_summary_df["variant_key"]], rotation=20, ha="right")
        ax2.set_ylabel("Mean F1")
        ax2.set_ylim(0.0, max(0.24, float(sparse_summary_df["mean_f1"].max()) + 0.03))
        ax2.set_title("B | Mean F1", fontsize=11.5, fontweight="bold")
        _clean_axes(ax2)

        fig.tight_layout()
        figs.extend(_save_figure(fig, out_dir / "variant_performance_sparse_panels"))

def _gini(vals: Sequence[float]) -> float:
    x = np.asarray(vals, dtype=float)
    x = x[np.isfinite(x) & (x >= 0)]
    if x.size == 0:
        return float("nan")
    total = float(np.sum(x))
    if total <= 0:
        return float("nan")
    x = np.sort(x)
    n = x.size
    return float((2 * np.sum((np.arange(1, n + 1)) * x) / (n * total)) - ((n + 1) / n))


def _entropy(vals: Sequence[float]) -> float:
    x = np.asarray(vals, dtype=float)
    x = x[np.isfinite(x) & (x > 0)]
    if x.size == 0:
        return float("nan")
    p = x / np.sum(x)
    return float(-np.sum(p * np.log2(p)))


def analyze_concentration(experiment_dir: Path, dataset: str, split: str, out_dir: Path, analysis_root: Optional[Path] = None) -> Dict[str, Any]:
    root_name = str(analysis_root) if analysis_root is not None else "analysis"
    gene = _collect_drug_tables(experiment_dir, dataset, split, "gene_importance.csv", root_name=root_name)
    mut = _collect_drug_tables(experiment_dir, dataset, split, "mutation_importance.csv", root_name=root_name)
    if gene.empty:
        raise FileNotFoundError("No gene_importance.csv files found")
    rows, contrib_rows = [], []
    for drug, g in gene.groupby("drug"):
        g = g.copy(); g["mean_abs_importance"] = _to_numeric(g.get("mean_abs_importance", g.get("mean_signed_importance"))).abs()
        g = g[np.isfinite(g["mean_abs_importance"]) & (g["mean_abs_importance"] >= 0)].sort_values("mean_abs_importance", ascending=False)
        total = float(g["mean_abs_importance"].sum())
        if total <= 0: continue
        vals = g["mean_abs_importance"].to_numpy(dtype=float); csum = np.cumsum(vals) / total
        mdrug = mut[mut["drug"] == drug].copy() if not mut.empty else pd.DataFrame()
        top10_mut_frac = np.nan
        if not mdrug.empty:
            mdrug["mean_abs_importance"] = _to_numeric(mdrug.get("mean_abs_importance", mdrug.get("mean_signed_importance"))).abs()
            mvals = mdrug[np.isfinite(mdrug["mean_abs_importance"])] ["mean_abs_importance"].sort_values(ascending=False).to_numpy(dtype=float)
            top10_mut_frac = float(np.sum(mvals[:10]) / np.sum(mvals)) if mvals.size and np.sum(mvals) > 0 else np.nan
        rows.append({"drug": drug, "n_genes": len(g), "top1_gene": _normalize_text(g.iloc[0].get("gene_name")), "top1_fraction": vals[0] / total, "top3_fraction": float(np.sum(vals[:3]) / total), "top5_fraction": float(np.sum(vals[:5]) / total), "n_genes_80pct": int(np.searchsorted(csum, 0.8) + 1), "gini_gene_importance": _gini(vals), "entropy_gene_importance": _entropy(vals), "top10_mutation_fraction": top10_mut_frac})
        top = g.head(8).copy(); top["fraction"] = top["mean_abs_importance"] / total
        for r in top.itertuples(index=False):
            contrib_rows.append({"drug": drug, "gene_name": getattr(r, "gene_name", ""), "fraction": float(getattr(r, "fraction"))})
        other = 1.0 - float(top["fraction"].sum())
        if other > 1e-9: contrib_rows.append({"drug": drug, "gene_name": "Other", "fraction": other})
    conc = pd.DataFrame(rows).sort_values("drug", key=lambda s: s.map(_drug_sort_key))
    contrib = pd.DataFrame(contrib_rows)
    conc_path = out_dir / "drug_explanation_concentration.csv"; contrib_path = out_dir / "drug_top_gene_contributions.csv"
    conc.to_csv(conc_path, index=False, encoding="utf-8-sig"); contrib.to_csv(contrib_path, index=False, encoding="utf-8-sig")
    figs = []
    if not conc.empty:
        _apply_nature_methods_style(); fig, ax1 = plt.subplots(figsize=(max(7.8, 0.42 * len(conc) + 3), 4.8))
        x = np.arange(len(conc)); ax1.bar(x, conc["top3_fraction"], color=PALETTE["blue"], edgecolor="#2F2F2F", linewidth=0.45)
        ax1.set_ylabel("Top-3 gene cumulative importance fraction"); ax1.set_ylim(0, min(1.05, max(1.0, float(conc["top3_fraction"].max()) * 1.15)))
        ax1.set_xticks(x); ax1.set_xticklabels([_display_drug(drug) for drug in conc["drug"]], rotation=45, ha="right"); _clean_axes(ax1)
        ax2 = ax1.twinx(); ax2.plot(x, conc["n_genes_80pct"], color=PALETTE["terracotta"], marker="o", linewidth=1.4, label="Genes for 80%")
        ax2.set_ylabel("Genes needed to reach 80% importance"); ax2.spines["top"].set_visible(False)
        ax1.set_title("Drug-level explanation concentration", fontsize=12, fontweight="bold")
        fig.tight_layout(); figs.extend(_save_figure(fig, out_dir / "drug_explanation_concentration_barplot"))
    if not contrib.empty:
        drugs = sorted(contrib["drug"].unique(), key=_drug_sort_key)
        top_genes_by_drug = [
            str(contrib[(contrib["drug"] == d) & (contrib["gene_name"] != "Other")].sort_values("fraction", ascending=False).iloc[0]["gene_name"])
            for d in drugs
            if not contrib[(contrib["drug"] == d) & (contrib["gene_name"] != "Other")].empty
        ]
        global_genes = contrib[contrib["gene_name"] != "Other"].groupby("gene_name")["fraction"].sum().sort_values(ascending=False).head(14).index.astype(str).tolist()
        genes = []
        for gene_name in [*top_genes_by_drug, *global_genes]:
            if gene_name not in genes:
                genes.append(gene_name)
        genes = genes + ["Other"]
        _apply_nature_methods_style(); fig, ax = plt.subplots(figsize=(max(8.0, 0.48 * len(drugs) + 3), 5.2))
        bottom = np.zeros(len(drugs)); cmap = plt.get_cmap("tab20")
        for i, gene_name in enumerate(genes):
            vals = [float(contrib[(contrib["drug"] == d) & (contrib["gene_name"] == gene_name)]["fraction"].sum()) for d in drugs]
            color = "#D8D8D8" if gene_name == "Other" else cmap(i % 20)
            ax.bar(np.arange(len(drugs)), vals, bottom=bottom, color=color, edgecolor="white", linewidth=0.35, label=gene_name)
            bottom += np.asarray(vals)
        ax.set_ylabel("Fraction of total gene importance"); ax.set_xticks(np.arange(len(drugs))); ax.set_xticklabels([_display_drug(drug) for drug in drugs], rotation=45, ha="right"); ax.set_ylim(0, 1.02)
        _clean_axes(ax); ax.set_title("Top gene contributions by drug", fontsize=12, fontweight="bold")
        ax.legend(loc="center left", bbox_to_anchor=(1.01, 0.5), fontsize=7.2, title="Gene")
        fig.tight_layout(); figs.extend(_save_figure(fig, out_dir / "drug_top_gene_stacked_barplot"))
    return {"rows": len(conc), "outputs": [str(conc_path), str(contrib_path), *figs]}


def _bool_series(s: pd.Series) -> pd.Series:
    if s.dtype == bool: return s
    return s.astype(str).str.strip().str.lower().isin({"true", "1", "yes", "y"})


def analyze_combination_effects(experiment_dir: Path, dataset: str, split: str, min_count: int, out_dir: Path, mutcomb_root: Optional[Path] = None) -> Dict[str, Any]:
    root = mutcomb_root if mutcomb_root is not None else experiment_dir / "analysis_mutcomb"
    if not root.is_dir(): raise FileNotFoundError(f"Missing {root}")
    summary_rows, pair_tables = [], []
    for drug_dir in sorted([p for p in root.iterdir() if p.is_dir()], key=lambda p: _drug_sort_key(p.name)):
        drug = drug_dir.name.upper()
        if drug in EXCLUDED_PLOT_DRUGS:
            continue
        ddir = drug_dir / f"{dataset}_{split}"
        strain = _read_csv_if_exists(ddir / "strain_screening.csv")
        pair = _read_csv_if_exists(ddir / "mutation_pair.csv")
        pair_ps = _read_csv_if_exists(ddir / "mutation_pair_per_strain.csv")
        if strain is None and pair is None: continue
        n_r_high = n_screened = screened_with_pair = screened_without_pair = 0
        if strain is not None and not strain.empty:
            true_r = strain.get("true_label", pd.Series("", index=strain.index)).astype(str).str.upper().eq("R")
            high = _to_numeric(strain.get("base_prob", np.nan)) >= _to_numeric(strain.get("screen_base_prob_threshold", pd.Series(0.7, index=strain.index))).fillna(0.7)
            n_r_high = int((true_r & high).sum())
            screen_pass = _bool_series(strain.get("screen_pass", pd.Series(False, index=strain.index)))
            n_screened = int(screen_pass.sum())
        n_pos = n_pos_hc = 0
        if pair is not None and not pair.empty:
            pair = pair.copy(); pair["drug"] = drug
            pair["mean_interaction_signed"] = _to_numeric(pair.get("mean_interaction_signed")); pair["count"] = _to_numeric(pair.get("count")).fillna(0)
            g1 = pair.get("gene_name_1", pd.Series("", index=pair.index)).astype(str)
            g2 = pair.get("gene_name_2", pd.Series("", index=pair.index)).astype(str)
            s1 = _to_numeric(pair.get("site_position_1", pd.Series(np.nan, index=pair.index)))
            s2 = _to_numeric(pair.get("site_position_2", pd.Series(np.nan, index=pair.index)))
            pair["same_gene_same_site_pair"] = g1.eq(g2) & s1.eq(s2) & s1.notna()
            pos = pair["mean_interaction_signed"] > 0
            hc = pos & (pair["count"] >= int(min_count))
            if "ci_cross_zero" in pair.columns:
                hc &= ~_bool_series(pair["ci_cross_zero"])
            pair["positive_interaction"] = pos; pair["high_confidence_positive"] = hc
            n_pos = int(pos.sum()); n_pos_hc = int(hc.sum())
            pair_tables.append(pair[pos].copy())
        if pair_ps is not None and not pair_ps.empty and strain is not None and not strain.empty:
            pps = pair_ps.copy(); pps["interaction_signed"] = _to_numeric(pps.get("interaction_signed")); pps["count_dummy"] = 1
            pos_strains = set(pps.loc[pps["interaction_signed"] > 0, "strain_id"].astype(str))
            screened_ids = set(strain.loc[_bool_series(strain.get("screen_pass", pd.Series(False, index=strain.index))), "strain_id"].astype(str))
            screened_with_pair = len(screened_ids & pos_strains); screened_without_pair = max(0, len(screened_ids) - screened_with_pair)
        summary_rows.append({"drug": drug, "n_resistant_high_confidence": n_r_high, "n_screened_combination_candidates": n_screened, "screened_fraction": n_screened / max(1, n_r_high), "n_screened_with_positive_pair": screened_with_pair, "n_screened_without_positive_pair": screened_without_pair, "n_pairs_positive": n_pos, "n_pairs_positive_high_confidence": n_pos_hc})
    summary = pd.DataFrame(summary_rows).sort_values("drug", key=lambda s: s.map(_drug_sort_key)) if summary_rows else pd.DataFrame()
    pairs = pd.concat(pair_tables, ignore_index=True) if pair_tables else pd.DataFrame()
    summary_path = out_dir / "combination_effect_summary.csv"; pairs_path = out_dir / "combination_effect_pairs.csv"
    filtered_pairs_path = out_dir / "combination_effect_pairs_filtered.csv"
    summary.to_csv(summary_path, index=False, encoding="utf-8-sig"); pairs.to_csv(pairs_path, index=False, encoding="utf-8-sig")
    if not pairs.empty and "same_gene_same_site_pair" in pairs.columns:
        pairs_for_plot = pairs.loc[~_bool_series(pairs["same_gene_same_site_pair"])].copy()
    else:
        pairs_for_plot = pairs.copy()
    if not pairs_for_plot.empty:
        pairs_for_plot["mean_interaction_signed"] = _to_numeric(pairs_for_plot.get("mean_interaction_signed"))
        pairs_for_plot["count"] = _to_numeric(pairs_for_plot.get("count")).fillna(0)
        pairs_for_plot = pairs_for_plot[pairs_for_plot["mean_interaction_signed"] > 0.2].copy()
        pairs_for_plot = (
            pairs_for_plot.sort_values(["drug", "mean_interaction_signed", "count"], ascending=[True, False, False])
            .groupby("drug", group_keys=False)
            .head(5)
            .copy()
        )
    pairs_for_plot.to_csv(filtered_pairs_path, index=False, encoding="utf-8-sig")
    figs = []
    if not summary.empty:
        _apply_nature_methods_style(); fig, ax = plt.subplots(figsize=(max(7.8, 0.45 * len(summary) + 3), 4.8))
        drugs = summary["drug"].tolist(); x = np.arange(len(drugs))
        if (summary["n_screened_with_positive_pair"] > 0).any():
            a = summary["n_resistant_high_confidence"] - summary["n_screened_combination_candidates"]
            b = summary["n_screened_with_positive_pair"]; c = summary["n_screened_without_positive_pair"]
            ax.bar(x, a, color=PALETTE["blue_light"], label="R high-confidence, not screened")
            ax.bar(x, b, bottom=a, color=PALETTE["terracotta"], label="Single-insufficient with positive pair")
            ax.bar(x, c, bottom=a+b, color=PALETTE["amber"], label="Single-insufficient without positive pair")
        else:
            a = summary["n_resistant_high_confidence"] - summary["n_screened_combination_candidates"]
            b = summary["n_screened_combination_candidates"]
            ax.bar(x, a, color=PALETTE["blue_light"], label="R high-confidence, not screened")
            ax.bar(x, b, bottom=a, color=PALETTE["terracotta"], label="Single-insufficient screened")
        ax.set_xticks(x); ax.set_xticklabels([_display_drug(drug) for drug in drugs], rotation=45, ha="right"); ax.set_ylabel("Number of strains")
        _clean_axes(ax)
        ax.legend(loc="upper left", bbox_to_anchor=(1.01, 1.0), fontsize=8)
        fig.tight_layout(); figs.extend(_save_figure(fig, out_dir / "combination_effect_by_drug_stacked"))
    if not pairs_for_plot.empty:
        top = pairs_for_plot.copy()
        top = top.sort_values(["mean_interaction_signed", "count"], ascending=[False, False])
        top["display_label"] = top.apply(_mutation_pair_display_label, axis=1).astype(str).str.slice(0, 90)
        top = top.iloc[::-1].reset_index(drop=True)
        _apply_nature_methods_style(); fig, ax = plt.subplots(figsize=(8.4, max(4.8, 0.24 * len(top) + 1.6)))
        drugs = sorted(top["drug"].unique(), key=_drug_sort_key); cmap = {d: plt.get_cmap("tab20")(i % 20) for i, d in enumerate(drugs)}
        ax.scatter(top["mean_interaction_signed"], np.arange(len(top)), s=_size_scale(top["count"], 30, 260), c=[cmap[d] for d in top["drug"]], edgecolors="#2F2F2F", linewidths=0.4, alpha=0.82)
        ax.set_yticks(np.arange(len(top))); ax.set_yticklabels(top["display_label"], fontsize=7)
        ax.set_xlabel("Mean signed interaction residual"); ax.set_ylabel("Mutation pair")
        _clean_axes(ax, grid="x")
        handles = [Line2D([0], [0], marker="o", color="w", markerfacecolor=cmap[d], markeredgecolor="#2F2F2F", label=_display_drug(d), markersize=6) for d in drugs]
        ax.legend(handles=handles, loc="center left", bbox_to_anchor=(1.01, 0.5), fontsize=7.5, title="Drug")
        fig.tight_layout(); figs.extend(_save_figure(fig, out_dir / "top_combination_pairs_dotplot"))
    return {"rows": len(summary), "outputs": [str(summary_path), str(pairs_path), str(filtered_pairs_path), *figs]}


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Generate additional Nature Methods-style analyses from existing DR analysis outputs.")
    p.add_argument("--experiment_dir", type=str, required=True)
    p.add_argument("--dataset", type=str, default="final")
    p.add_argument("--split", type=str, default="all")
    p.add_argument("--who_csv", type=str, default=str(DEFAULT_WHO_CSV))
    p.add_argument("--top_k", type=str, default="10,20,50")
    p.add_argument("--min_count", type=int, default=5)
    p.add_argument("--output_dir", type=str, default="")
    p.add_argument("--analysis_root", type=str, default="", help="Analysis root directory (default: <experiment_dir>/analysis; pass the joint directory for joint analysis)")
    p.add_argument("--mutcomb_root", type=str, default="", help="mutcomb root directory (default: <experiment_dir>/analysis_mutcomb; pass the joint directory for joint analysis)")
    p.add_argument("--noval_root", type=str, default="", help="analyze_noval root directory (default: <experiment_dir>/analyze_noval; pass the joint directory for joint analysis)")
    return p.parse_args()


def main() -> None:
    args = parse_args()
    experiment_dir = Path(args.experiment_dir).expanduser().resolve()
    out_dir = Path(args.output_dir).expanduser().resolve() if args.output_dir else experiment_dir / "analysis_additional"
    out_dir.mkdir(parents=True, exist_ok=True)
    top_k = _parse_top_k(args.top_k)
    who_csv = Path(args.who_csv).expanduser().resolve()
    analysis_root = Path(args.analysis_root).expanduser().resolve() if args.analysis_root else None
    mutcomb_root = Path(args.mutcomb_root).expanduser().resolve() if args.mutcomb_root else None
    noval_root = Path(args.noval_root).expanduser().resolve() if args.noval_root else None
    manifest: Dict[str, Any] = {"timestamp": datetime.now().isoformat(timespec="seconds"), "experiment_dir": str(experiment_dir), "dataset": args.dataset, "split": args.split, "analysis_root": str(analysis_root), "mutcomb_root": str(mutcomb_root), "noval_root": str(noval_root), "modules": {}}
    modules = [
        ("who_topk", lambda: analyze_who_topk(experiment_dir, args.dataset, args.split, who_csv, top_k, out_dir, analysis_root=analysis_root)),
        ("candidate_importance_association", lambda: analyze_candidate_association(experiment_dir, out_dir, who_csv, noval_root=noval_root)),
        ("lineage_diagnostic", lambda: analyze_lineage_diagnostic(experiment_dir, out_dir, noval_root=noval_root)),
        ("explanation_concentration", lambda: analyze_concentration(experiment_dir, args.dataset, args.split, out_dir, analysis_root=analysis_root)),
        ("combination_effects", lambda: analyze_combination_effects(experiment_dir, args.dataset, args.split, int(args.min_count), out_dir, mutcomb_root=mutcomb_root)),
    ]
    try:
        variant_result = analyze_variant_performance_comparison(experiment_dir, args.dataset, args.split, out_dir)
        variant_result["status"] = "done"
        manifest["modules"]["variant_performance_comparison"] = variant_result
        print(f"[done] variant_performance_comparison: rows={variant_result.get('rows', 0)}")
        for out in variant_result.get("outputs", []):
            print(f"[done] wrote {out}")
    except Exception as exc:
        manifest["modules"]["variant_performance_comparison"] = {"status": "skipped", "reason": str(exc)}
        print(f"[skip] variant_performance_comparison: {exc}")
    for name, fn in modules:
        try:
            result = fn(); result["status"] = "done"; manifest["modules"][name] = result
            print(f"[done] {name}: rows={result.get('rows', 0)}")
            for out in result.get("outputs", []): print(f"[done] wrote {out}")
        except Exception as exc:
            manifest["modules"][name] = {"status": "skipped", "reason": str(exc)}
            print(f"[skip] {name}: {exc}")
    manifest_path = out_dir / "additional_analysis_manifest.json"
    with manifest_path.open("w", encoding="utf-8") as f:
        json.dump(manifest, f, ensure_ascii=False, indent=2)
    print(f"[done] wrote {manifest_path}")


if __name__ == "__main__":
    main()

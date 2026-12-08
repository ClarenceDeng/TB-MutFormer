#!/usr/bin/env python3
from __future__ import annotations

import argparse
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from annotation_utils import resolve_canonical_gene_name


PACKAGE_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_WHO_CSV = PACKAGE_ROOT / "data" / "WHO_mut.csv"
EXCLUDED_DRUGS = {"BDQ", "CFZ", "DLM", "LZD"}
NATURE_BLUE_FILL = "#6f8fb3"
NATURE_BLUE_EDGE = "#3e5f82"


def _normalize_text(value: Any) -> str:
    if value is None:
        return ""
    if isinstance(value, float) and np.isnan(value):
        return ""
    return str(value).strip()


def _parse_site_label_to_key(site_label: str) -> Optional[Tuple[str, str]]:
    """Parse site label like 'katG:p.Ser315Thr' into (gene, mutation)."""
    text = _normalize_text(site_label)
    if not text:
        return None
    idx = text.find(":")
    if idx < 0:
        idx = text.find("_")
        if idx < 0:
            return None
    gene = resolve_canonical_gene_name(text[:idx].strip())
    mut = text[idx + 1 :].strip()
    if not gene or not mut:
        return None
    return gene, mut


def _build_who_index(who_df: pd.DataFrame) -> Dict[Tuple[str, str, str], Dict[str, Any]]:
    """Build index keyed by (DRUG, gene, mutation)."""
    idx: Dict[Tuple[str, str, str], Dict[str, Any]] = {}
    work = who_df.copy()
    work["drug"] = work["drug"].astype(str).str.strip().str.upper()
    work["gene"] = work["gene"].astype(str).str.strip()
    work["mutation"] = work["mutation"].astype(str).str.strip()
    work["mut_rank"] = pd.to_numeric(work["mut_rank"], errors="coerce")

    for row in work.itertuples(index=False):
        key = (str(row.drug), str(row.gene), str(row.mutation))
        idx[key] = {
            "who_rank": int(row.mut_rank) if pd.notna(row.mut_rank) else np.nan,
            "who_tier": _normalize_text(getattr(row, "tier", "")),
            "who_variant": _normalize_text(getattr(row, "variant", "")),
        }
    return idx


def _find_mutation_single_file(drug_dir: Path, dataset: str, split: str) -> Optional[Path]:
    p = drug_dir / f"{dataset}_{split}" / "mutation_single.csv"
    if p.is_file():
        return p
    alt = drug_dir / f"{dataset}_{split}" / "mutation_single_per_strain.csv"
    if alt.is_file():
        return alt
    return None


def _load_single_as_summary(path: Path) -> pd.DataFrame:
    df = pd.read_csv(path, low_memory=False)
    if df.empty:
        return df

    # If already summary format, keep directly.
    if {"mean_abs_single_importance", "site_label", "gene_name"}.issubset(set(df.columns)):
        out = df.copy()
        out["mean_abs_single_importance"] = pd.to_numeric(out["mean_abs_single_importance"], errors="coerce")
        return out

    # Per-strain input must contain the per-strain importance columns; an empty
    # DataFrame here would silently produce an empty WHO-grade table. Fail loudly.
    required = {"gene_name", "site_label", "single_importance_signed"}
    if not required.issubset(set(df.columns)):
        raise ValueError(
            f"analyze_who per-strain input is missing required columns {sorted(required)}; "
            f"got {sorted(df.columns)}. No silent empty result."
        )

    work = df.copy()
    work["single_importance_signed"] = pd.to_numeric(work["single_importance_signed"], errors="coerce")
    group_cols = [
        col
        for col in [
            "drug",
            "dataset",
            "gene_name",
            "site_position",
            "mutation_label",
            "site_label",
            "event_key",
        ]
        if col in work.columns
    ]
    rows: List[Dict[str, Any]] = []
    for keys, group in work.groupby(group_cols, dropna=False):
        if not isinstance(keys, tuple):
            keys = (keys,)
        row = {col: val for col, val in zip(group_cols, keys)}
        vals = pd.to_numeric(group["single_importance_signed"], errors="coerce").dropna().to_numpy(dtype=float)
        row["count"] = int(vals.size)
        row["mean_single_importance_signed"] = float(np.mean(vals)) if vals.size else float("nan")
        row["mean_abs_single_importance"] = float(np.mean(np.abs(vals))) if vals.size else float("nan")
        rows.append(row)
    return pd.DataFrame(rows)


def _apply_nature_methods_style() -> None:
    plt.rcParams.update(
        {
            "figure.facecolor": "white",
            "axes.facecolor": "white",
            "axes.edgecolor": "#222222",
            "axes.linewidth": 1.1,
            "axes.grid": True,
            "grid.color": "#e0e0e0",
            "grid.linewidth": 0.7,
            "grid.alpha": 0.9,
            "font.size": 10.5,
            "font.family": "DejaVu Sans",
            "xtick.color": "#222222",
            "ytick.color": "#222222",
            "xtick.major.width": 1.0,
            "ytick.major.width": 1.0,
        }
    )


def _prepare_rank_data(df: pd.DataFrame) -> Tuple[pd.DataFrame, List[int], List[np.ndarray]]:
    plot_df = df.copy()
    plot_df["who_rank"] = pd.to_numeric(plot_df["who_rank"], errors="coerce")
    plot_df["mean_abs_single_importance"] = pd.to_numeric(plot_df["mean_abs_single_importance"], errors="coerce")
    plot_df = plot_df[plot_df["who_rank"].isin([1, 2, 3, 4, 5])]
    plot_df = plot_df[np.isfinite(plot_df["mean_abs_single_importance"])]

    ranks = [1, 2, 3, 4, 5]
    data = [plot_df.loc[plot_df["who_rank"] == r, "mean_abs_single_importance"].to_numpy(dtype=float) for r in ranks]
    data = [d if d.size else np.array([np.nan]) for d in data]
    return plot_df, ranks, data


def _finalize_axes(ax: plt.Axes, ranks: List[int], title: str, *, clip_to_unit: bool = True) -> None:
    ax.set_xlabel("WHO mutation rank")
    ax.set_ylabel("Single-mutation importance (abs)")
    ax.set_xticks(ranks)
    ax.set_xticklabels([str(r) for r in ranks])
    ax.set_xlim(0.4, 5.6)
    if clip_to_unit:
        ax.set_ylim(0.0, 1.0)
        ax.set_yticks(np.arange(0.0, 1.01, 0.1))
    else:
        y0, y1 = ax.get_ylim()
        y_upper = float(max(1.0, y1))
        y_upper = float(np.ceil(y_upper * 10.0) / 10.0)
        ax.set_ylim(0.0, y_upper)
        ax.set_yticks(np.arange(0.0, y_upper + 1e-9, 0.1))
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.set_title(title, fontsize=11.5, pad=10)


def _draw_boxplot(df: pd.DataFrame, out_path: Path, *, title_suffix: str = "") -> None:
    plot_df, ranks, data = _prepare_rank_data(df)

    plot_df = df.copy()

    _apply_nature_methods_style()
    fig, ax = plt.subplots(figsize=(8.8, 5.6), facecolor="white")

    mono_fill = NATURE_BLUE_FILL
    mono_edge = NATURE_BLUE_EDGE
    bp = ax.boxplot(
        data,
        positions=ranks,
        widths=0.46,
        patch_artist=True,
        showfliers=False,
        medianprops={"color": "#1e2f42", "linewidth": 1.4},
        whiskerprops={"color": NATURE_BLUE_EDGE, "linewidth": 1.0},
        capprops={"color": NATURE_BLUE_EDGE, "linewidth": 1.0},
        boxprops={"edgecolor": mono_edge, "linewidth": 1.0},
    )
    for patch in bp["boxes"]:
        patch.set_facecolor(mono_fill)
        patch.set_alpha(0.50)

    # Add n annotations above each box.
    for r in ranks:
        n = int(plot_df.loc[plot_df["who_rank"] == r].shape[0])
        if n == 0:
            continue
        y_max = float(np.nanmax(plot_df.loc[plot_df["who_rank"] == r, "mean_abs_single_importance"]))
        if not np.isfinite(y_max):
            continue
        ax.text(r, y_max * 1.03 if y_max > 0 else y_max + 0.02, f"n={n}", ha="center", va="bottom", fontsize=8, color="#444444")

    title = "WHO rank vs single-mutation importance"
    if title_suffix:
        title = f"{title} ({title_suffix})"
    _finalize_axes(ax, ranks, title, clip_to_unit=True)

    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    fig.savefig(out_path, dpi=300)
    plt.close(fig)


def _draw_violin(df: pd.DataFrame, out_path: Path, *, title_suffix: str = "") -> None:
    plot_df, ranks, data = _prepare_rank_data(df)

    _apply_nature_methods_style()
    fig, ax = plt.subplots(figsize=(8.8, 5.6), facecolor="white")

    # Matplotlib violinplot requires each group to have multiple elements.
    # Build violins only for groups with >=2 points; sparse groups get point fallback.
    dense_positions: List[float] = []
    dense_data: List[np.ndarray] = []
    sparse_points: List[Tuple[float, float]] = []
    for pos, vals in zip(ranks, data):
        arr = np.asarray(vals, dtype=float)
        arr = arr[np.isfinite(arr)]
        if arr.size >= 2:
            dense_positions.append(float(pos))
            dense_data.append(arr)
        elif arr.size == 1:
            sparse_points.append((float(pos), float(arr[0])))

    if dense_data:
        vp = ax.violinplot(
            dense_data,
            positions=dense_positions,
            widths=0.78,
            showmeans=False,
            showmedians=False,
            showextrema=False,
        )
        for body in vp["bodies"]:
            body.set_facecolor(NATURE_BLUE_FILL)
            body.set_edgecolor(NATURE_BLUE_EDGE)
            body.set_linewidth(0.9)
            body.set_alpha(0.35)

    if sparse_points:
        ax.scatter(
            [p[0] for p in sparse_points],
            [p[1] for p in sparse_points],
            s=22,
            color=NATURE_BLUE_EDGE,
            alpha=0.9,
            zorder=5,
            marker="o",
        )
    # Overlay boxplot inside violins.
    bp_inner = ax.boxplot(
        data,
        positions=ranks,
        widths=0.22,
        patch_artist=True,
        showfliers=False,
        medianprops={"color": "#1e2f42", "linewidth": 1.2},
        whiskerprops={"color": NATURE_BLUE_EDGE, "linewidth": 0.9},
        capprops={"color": NATURE_BLUE_EDGE, "linewidth": 0.9},
        boxprops={"edgecolor": NATURE_BLUE_EDGE, "linewidth": 0.9},
        zorder=4,
    )
    for patch in bp_inner["boxes"]:
        patch.set_facecolor("#e8eef5")
        patch.set_alpha(0.85)

    # Add n annotations above each violin.
    for r in ranks:
        n = int(plot_df.loc[plot_df["who_rank"] == r].shape[0])
        if n == 0:
            continue
        y_max = float(np.nanmax(plot_df.loc[plot_df["who_rank"] == r, "mean_abs_single_importance"]))
        if not np.isfinite(y_max):
            continue
        ax.text(r, y_max * 1.03 if y_max > 0 else y_max + 0.02, f"n={n}", ha="center", va="bottom", fontsize=8, color="#444444")

    title = "WHO rank vs single-mutation importance"
    if title_suffix:
        title = f"{title} ({title_suffix})"
    _finalize_axes(ax, ranks, title, clip_to_unit=False)

    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    fig.savefig(out_path, dpi=300)
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(description="Aggregate mutation_single files across drugs and analyze WHO ranks.")
    parser.add_argument("--experiment_dir", type=str, required=True, help="Experiment directory containing analysis_mutcomb/<drug>/<dataset>_<split>/")
    parser.add_argument("--dataset", type=str, default="final", help="Dataset tag, default final")
    parser.add_argument("--split", type=str, default="all", help="Split tag, default all")
    parser.add_argument("--who_csv", type=str, default=str(DEFAULT_WHO_CSV), help="Path to WHO_mut.csv (default <package root>/data/WHO_mut.csv)")
    parser.add_argument("--mutcomb_root", type=str, default="", help="mutcomb root dir (default <experiment_dir>/analysis_mutcomb; use the joint *_joint_all_data dir for the joint WHO analysis)")
    parser.add_argument("--out_dir", type=str, default="", help="explicit output dir (default <experiment_dir>/analyze_who)")
    args = parser.parse_args()

    exp_dir = Path(args.experiment_dir).expanduser().resolve()
    who_csv = Path(args.who_csv).expanduser().resolve()
    out_dir = Path(args.out_dir).expanduser().resolve() if args.out_dir else exp_dir / "analyze_who"
    out_dir.mkdir(parents=True, exist_ok=True)

    mutcomb_root = Path(args.mutcomb_root).expanduser().resolve() if args.mutcomb_root else exp_dir / "analysis_mutcomb"
    if not mutcomb_root.is_dir():
        raise FileNotFoundError(f"analysis_mutcomb not found: {mutcomb_root}")

    who_df = pd.read_csv(who_csv, low_memory=False)
    who_index = _build_who_index(who_df)

    rows: List[Dict[str, Any]] = []
    for child in sorted(mutcomb_root.iterdir()):
        if not child.is_dir():
            continue
        drug = child.name.strip().upper()
        single_path = _find_mutation_single_file(child, args.dataset, args.split)
        if single_path is None:
            continue

        single_df = _load_single_as_summary(single_path)
        if single_df.empty:
            continue

        for row in single_df.itertuples(index=False):
            gene_name = resolve_canonical_gene_name(_normalize_text(getattr(row, "gene_name", "")))
            site_label = _normalize_text(getattr(row, "site_label", ""))
            parsed = _parse_site_label_to_key(site_label)
            if parsed is None:
                who_gene, who_mut = gene_name, ""
            else:
                who_gene, who_mut = parsed

            who_meta = who_index.get((drug, who_gene, who_mut), None)
            rows.append(
                {
                    "drug": drug,
                    "dataset": _normalize_text(getattr(row, "dataset", args.dataset)),
                    "gene_name": gene_name,
                    "site_position": pd.to_numeric(getattr(row, "site_position", np.nan), errors="coerce"),
                    "mutation_label": _normalize_text(getattr(row, "mutation_label", "")),
                    "site_label": site_label,
                    "event_key": _normalize_text(getattr(row, "event_key", "")),
                    "count": pd.to_numeric(getattr(row, "count", np.nan), errors="coerce"),
                    "mean_single_importance_signed": pd.to_numeric(getattr(row, "mean_single_importance_signed", np.nan), errors="coerce"),
                    "mean_abs_single_importance": pd.to_numeric(getattr(row, "mean_abs_single_importance", np.nan), errors="coerce"),
                    "who_gene": who_gene,
                    "who_mutation": who_mut,
                    "who_rank": (who_meta or {}).get("who_rank", np.nan),
                    "who_tier": (who_meta or {}).get("who_tier", ""),
                    "who_variant": (who_meta or {}).get("who_variant", ""),
                    "who_matched": bool(who_meta is not None),
                }
            )

    all_df = pd.DataFrame(rows)
    out_csv = out_dir / f"who_single_importance_{args.dataset}_{args.split}.csv"
    all_df.to_csv(out_csv, index=False)

    # Prepare standard subsets.
    filtered_df = all_df.copy()
    filtered_df["count"] = pd.to_numeric(filtered_df.get("count"), errors="coerce")
    filtered_df = filtered_df[filtered_df["count"] >= 10].copy()

    all_df_no_4drugs = all_df[~all_df["drug"].astype(str).str.upper().isin(EXCLUDED_DRUGS)].copy()
    filtered_no_4drugs = filtered_df[~filtered_df["drug"].astype(str).str.upper().isin(EXCLUDED_DRUGS)].copy()

    # 8 plots: (all / no4drugs) x (all_counts / count>=10) x (box / violin)
    outputs = []

    boxplot_path = out_dir / f"who_boxplot_{args.dataset}_{args.split}.png"
    _draw_boxplot(all_df, boxplot_path)
    outputs.append(boxplot_path)

    violin_path = out_dir / f"who_violin_{args.dataset}_{args.split}.png"
    _draw_violin(all_df, violin_path)
    outputs.append(violin_path)

    boxplot_count10_path = out_dir / f"who_boxplot_count_ge10_{args.dataset}_{args.split}.png"
    _draw_boxplot(filtered_df, boxplot_count10_path, title_suffix="count ≥ 10")
    outputs.append(boxplot_count10_path)

    violin_count10_path = out_dir / f"who_violin_count_ge10_{args.dataset}_{args.split}.png"
    _draw_violin(filtered_df, violin_count10_path, title_suffix="count ≥ 10")
    outputs.append(violin_count10_path)

    boxplot_no4_path = out_dir / f"who_boxplot_no_BDQ_CFZ_DLM_LZD_{args.dataset}_{args.split}.png"
    _draw_boxplot(all_df_no_4drugs, boxplot_no4_path, title_suffix="exclude BDQ/CFZ/DLM/LZD")
    outputs.append(boxplot_no4_path)

    violin_no4_path = out_dir / f"who_violin_no_BDQ_CFZ_DLM_LZD_{args.dataset}_{args.split}.png"
    _draw_violin(all_df_no_4drugs, violin_no4_path, title_suffix="exclude BDQ/CFZ/DLM/LZD")
    outputs.append(violin_no4_path)

    boxplot_no4_count10_path = out_dir / f"who_boxplot_no_BDQ_CFZ_DLM_LZD_count_ge10_{args.dataset}_{args.split}.png"
    _draw_boxplot(filtered_no_4drugs, boxplot_no4_count10_path, title_suffix="exclude BDQ/CFZ/DLM/LZD, count ≥ 10")
    outputs.append(boxplot_no4_count10_path)

    violin_no4_count10_path = out_dir / f"who_violin_no_BDQ_CFZ_DLM_LZD_count_ge10_{args.dataset}_{args.split}.png"
    _draw_violin(filtered_no_4drugs, violin_no4_count10_path, title_suffix="exclude BDQ/CFZ/DLM/LZD, count ≥ 10")
    outputs.append(violin_no4_count10_path)

    matched = int(all_df.get("who_matched", pd.Series(dtype=bool)).sum()) if not all_df.empty else 0
    print(f"[done] wrote {out_csv}")
    for p in outputs:
        print(f"[done] wrote {p}")
    print(f"[info] rows={len(all_df)}, who_matched={matched}")
    print(f"[info] rows_count_ge10={len(filtered_df)}")
    print(f"[info] rows_excluding_BDQ_CFZ_DLM_LZD={len(all_df_no_4drugs)}")
    print(f"[info] rows_excluding_BDQ_CFZ_DLM_LZD_count_ge10={len(filtered_no_4drugs)}")


if __name__ == "__main__":
    main()

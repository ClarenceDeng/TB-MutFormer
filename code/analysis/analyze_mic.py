#!/usr/bin/env python3
"""Analyze relation between per-strain base_prob and MIC levels.

Workflow:
1) Scan <experiment_dir>/analysis/<drug>/<dataset>_<split>/mutation_importance_per_strain.csv
2) For each (drug, strain), deduplicate repeated base_prob rows inside one file
3) Save base_prob summary to <experiment_dir>/analysis_mic/base_prob_summary.csv
4) Match summary with MIC.csv using drug alias mapping and ENA_RUN
5) Build per-drug violin plots: x=MIC level (low->high), y=base_prob
"""

from __future__ import annotations

import argparse
import sys, os as _os
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap, to_rgb
from matplotlib.patches import Patch
from matplotlib.lines import Line2D

# Keep import behavior consistent with other scripts in this repo.
_PACKAGE_ROOT = Path(__file__).resolve().parents[2]
for _p in (str(_PACKAGE_ROOT / "code" / "tbmutformer"), str(_PACKAGE_ROOT / "code" / "analysis")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from config import _MIC_DRUG_MAP, _parse_mic_value


def _normalize_text(v: Any) -> str:
    if v is None or (isinstance(v, float) and np.isnan(v)):
        return ""
    return str(v).strip()


def _mic_level_key(v: float) -> str:
    if not np.isfinite(v) or v <= 0:
        return ""
    # Keep deterministic label precision while preserving level order.
    if abs(v - round(v)) < 1e-8:
        return str(int(round(v)))
    return f"{v:g}"


def _normalize_mic_label(raw: Any) -> str:
    """Keep MIC textual operators for axis labels (e.g. <=0.25, >8)."""
    s = _normalize_text(raw)
    if not s:
        return ""
    # Normalize common unicode operators while preserving semantics.
    s = s.replace("≤", "<=").replace("≥", ">=")
    s = s.replace(" ", "")
    return s


def _pretty_mic_label(label: Any) -> str:
    """Render comparison operators for plotting labels."""
    s = _normalize_text(label)
    if not s:
        return ""
    return s.replace("<=", "≤").replace(">=", "≥")


def _normalize_mic_binary(v: Any) -> str:
    t = _normalize_text(v).upper()
    if t in {"S", "I", "R"}:
        return t
    # Handle possible long-form labels.
    if t.startswith("SUSC"):
        return "S"
    if t.startswith("RES"):
        return "R"
    if t.startswith("INT"):
        return "I"
    return ""


def _binary_severity(v: str) -> Optional[float]:
    if v == "S":
        return 0.0
    if v == "I":
        return 0.5
    if v == "R":
        return 1.0
    return None


def _blend_with_black(hex_color: str, ratio: float = 0.28) -> Tuple[float, float, float]:
    r, g, b = to_rgb(hex_color)
    k = max(0.0, min(1.0, float(ratio)))
    return (r * (1.0 - k), g * (1.0 - k), b * (1.0 - k))


def _collect_base_prob_summary(experiment_dir: Path, dataset: str, split: str) -> pd.DataFrame:
    analysis_root = experiment_dir / "analysis"
    if not analysis_root.is_dir():
        raise FileNotFoundError(f"analysis directory not found: {analysis_root}")

    rows: List[Dict[str, Any]] = []
    pattern = f"*/{dataset}_{split}/mutation_importance_per_strain.csv"
    for csv_path in sorted(analysis_root.glob(pattern)):
        drug = csv_path.parent.parent.name.strip().upper()
        df = pd.read_csv(csv_path, low_memory=False)
        required = {"strain_id", "base_prob"}
        if not required.issubset(set(df.columns)):
            print(f"[warn] skip {csv_path}: missing columns {sorted(required - set(df.columns))}")
            continue

        work = df[["strain_id", "base_prob"]].copy()
        work["strain_id"] = work["strain_id"].astype(str).str.strip()
        work["base_prob"] = pd.to_numeric(work["base_prob"], errors="coerce")
        work = work[(work["strain_id"] != "") & np.isfinite(work["base_prob"])].copy()
        if work.empty:
            continue

        # Deduplicate repeated rows for the same strain in one file.
        dedup = work.drop_duplicates(subset=["strain_id", "base_prob"]).copy()

        # One base_prob per strain (usually identical); if multiple still remain,
        # use mean as stable representative.
        grouped = (
            dedup.groupby("strain_id", as_index=False)["base_prob"]
            .mean()
            .rename(columns={"base_prob": "base_prob"})
        )

        grouped["drug"] = drug
        grouped["dataset"] = dataset
        grouped["split"] = split
        grouped["source_file"] = str(csv_path)

        rows.extend(grouped.to_dict("records"))

    out = pd.DataFrame(rows)
    if out.empty:
        return pd.DataFrame(columns=["drug", "dataset", "split", "strain_id", "base_prob", "source_file"])

    out = out[["drug", "dataset", "split", "strain_id", "base_prob", "source_file"]].copy()
    out = out.sort_values(["drug", "strain_id"]).reset_index(drop=True)
    return out


def _load_mic_long(mic_csv: Path) -> pd.DataFrame:
    if not mic_csv.is_file():
        raise FileNotFoundError(f"MIC csv not found: {mic_csv}")

    mic_df = pd.read_csv(mic_csv, dtype=str, low_memory=False)
    if "ENA_RUN" not in mic_df.columns:
        raise ValueError(f"MIC csv missing ENA_RUN column: {mic_csv}")

    rows: List[Dict[str, Any]] = []
    for _, row in mic_df.iterrows():
        strain_id = _normalize_text(row.get("ENA_RUN"))
        if not strain_id:
            continue

        for drug_abbr, mic_prefix in _MIC_DRUG_MAP.items():
            mic_raw = row.get(f"{mic_prefix}_MIC")
            mic_val = _parse_mic_value(mic_raw)
            if mic_val is None or (not np.isfinite(mic_val)) or mic_val <= 0:
                continue

            quality = _normalize_text(row.get(f"{mic_prefix}_PHENOTYPE_QUALITY")).upper()
            binary = _normalize_mic_binary(row.get(f"{mic_prefix}_BINARY_PHENOTYPE"))
            rows.append(
                {
                    "strain_id": strain_id,
                    "drug": str(drug_abbr).upper(),
                    "mic_prefix": mic_prefix,
                    "mic_value": float(mic_val),
                    "mic_level": _mic_level_key(float(mic_val)),
                    "mic_label_raw": _normalize_mic_label(mic_raw),
                    "mic_quality": quality,
                    "mic_binary": binary,
                }
            )

    out = pd.DataFrame(rows)
    if out.empty:
        return pd.DataFrame(columns=["strain_id", "drug", "mic_prefix", "mic_value", "mic_level", "mic_label_raw", "mic_quality", "mic_binary"])

    return out


def _plot_violin_per_drug(merged: pd.DataFrame, output_dir: Path) -> List[Path]:
    plot_paths: List[Path] = []
    if merged.empty:
        return plot_paths

    for drug, df_drug in merged.groupby("drug"):
        work = df_drug.copy()
        work = work[np.isfinite(work["base_prob"]) & np.isfinite(work["mic_value"])].copy()
        if work.empty:
            continue

        order_vals = sorted(work["mic_value"].dropna().unique().tolist())
        level_to_rank = {v: i for i, v in enumerate(order_vals)}
        work["mic_rank"] = work["mic_value"].map(level_to_rank)

        # Prefer original MIC labels (with operators like <=, >) for x-axis display.
        value_to_label: Dict[float, str] = {}
        for val in order_vals:
            sub = work.loc[work["mic_value"] == val, "mic_label_raw"].astype(str)
            sub = sub[sub.str.strip() != ""]
            if len(sub) > 0:
                value_to_label[val] = sub.value_counts().idxmax()
            else:
                value_to_label[val] = _mic_level_key(float(val))

        grouped = [work.loc[work["mic_rank"] == i, "base_prob"].values for i in range(len(order_vals))]
        counts = [int(len(g)) for g in grouped]
        # Need at least two groups to form a meaningful violin chart.
        non_empty_groups = [g for g in grouped if len(g) > 0]
        if len(non_empty_groups) == 0:
            continue

        # Nature-like progression palette from Susceptible -> Intermediate -> Resistant.
        # Green -> Amber -> Red, with smooth severity interpolation.
        progression_cmap = LinearSegmentedColormap.from_list(
            "sir_progression",
            ["#1b9e77", "#e6ab02", "#d95f02"],
            N=256,
        )
        class_color_map = {
            "S": progression_cmap(0.0),
            "I": progression_cmap(0.5),
            "R": progression_cmap(1.0),
        }

        level_severity: List[float] = []
        for i in range(len(order_vals)):
            lvl = work.loc[work["mic_rank"] == i, ["mic_binary"]].copy()
            sev_vals: List[float] = []
            for b in lvl["mic_binary"].astype(str).tolist():
                sev = _binary_severity(_normalize_mic_binary(b))
                if sev is not None:
                    sev_vals.append(float(sev))
            if sev_vals:
                level_severity.append(float(np.mean(sev_vals)))
            else:
                # Fallback: use rank-based progression when binary labels are unavailable.
                denom = max(1, len(order_vals) - 1)
                level_severity.append(float(i / denom))

        fig, ax = plt.subplots(figsize=(max(8.0, 0.6 * len(order_vals) + 2.5), 5.0))
        parts = ax.violinplot(
            grouped,
            positions=np.arange(1, len(order_vals) + 1),
            widths=0.8,
            showmeans=False,
            showmedians=False,
            showextrema=False,
        )
        for i, body in enumerate(parts["bodies"]):
            sev = max(0.0, min(1.0, float(level_severity[i])))
            face = progression_cmap(sev)
            edge = (
                max(0.0, face[0] * 0.65),
                max(0.0, face[1] * 0.65),
                max(0.0, face[2] * 0.65),
            )
            body.set_facecolor(face)
            body.set_edgecolor(edge)
            body.set_alpha(0.6)

        # Overlay compact boxplots inside each violin.
        bp = ax.boxplot(
            grouped,
            positions=np.arange(1, len(order_vals) + 1),
            widths=0.24,
            patch_artist=True,
            showfliers=False,
            medianprops={"color": "#111111", "linewidth": 1.2},
            whiskerprops={"color": "#2f2f2f", "linewidth": 1.0},
            capprops={"color": "#2f2f2f", "linewidth": 1.0},
            boxprops={"edgecolor": "#2f2f2f", "linewidth": 1.0},
        )
        for patch in bp["boxes"]:
            patch.set_facecolor("#f8f8f8")
            patch.set_alpha(0.9)

        ax.set_xticks(np.arange(1, len(order_vals) + 1))
        xtick_labels = [
            f"{_pretty_mic_label(value_to_label.get(v, _mic_level_key(v)))}\n(n={counts[i]})"
            for i, v in enumerate(order_vals)
        ]
        ax.set_xticklabels(xtick_labels, rotation=45, ha="right")
        ax.set_xlabel("MIC level (low to high)")
        ax.set_ylabel("base_prob")
        ax.set_ylim(0.0, 1.0)
        ax.set_yticks(np.arange(0.0, 1.01, 0.1))
        ax.axhline(0.5, color="#b22222", linestyle="--", linewidth=1.0, alpha=0.85)
        ax.set_title(f"{drug}: base_prob vs MIC level")
        ax.grid(axis="y", linestyle="--", linewidth=0.6, alpha=0.35)

        legend_handles = [
            Patch(facecolor=class_color_map["S"], edgecolor="#3a3a3a", label="Susceptible (S)"),
            Patch(facecolor=class_color_map["I"], edgecolor="#3a3a3a", label="Intermediate (I)"),
            Patch(facecolor=class_color_map["R"], edgecolor="#3a3a3a", label="Resistant (R)"),
        ]
        ax.legend(
            handles=legend_handles,
            loc="lower right",
            ncol=3,
            fontsize=8,
            frameon=True,
            columnspacing=0.8,
            handletextpad=0.5,
            borderaxespad=0.6,
        )

        # Keep a clear threshold annotation without crowding the class legend.
        ax.text(
            0.99,
            0.53,
            "classification threshold = 0.5",
            transform=ax.transAxes,
            ha="right",
            va="bottom",
            fontsize=8,
            color="#b22222",
        )

        out_path = output_dir / f"{drug}_base_prob_vs_mic_violin.png"
        fig.tight_layout()
        fig.savefig(out_path, dpi=300)
        plt.close(fig)
        plot_paths.append(out_path)

    return plot_paths


def main() -> None:
    parser = argparse.ArgumentParser(description="Analyze base_prob vs MIC levels from per-strain mutation importance outputs.")
    parser.add_argument("--experiment_dir", type=str, required=True, help="Experiment directory containing analysis/<drug>/<dataset>_<split>/")
    parser.add_argument("--dataset", type=str, default="final", help="Dataset tag, default final")
    parser.add_argument("--split", type=str, default="all", help="Split tag, default all")
    parser.add_argument("--mic_csv", type=str, default="", help="Path to MIC.csv (default: <package root>/data/MIC.csv)")
    args = parser.parse_args()

    experiment_dir = Path(args.experiment_dir).expanduser().resolve()
    output_dir = experiment_dir / "analysis_mic"
    output_dir.mkdir(parents=True, exist_ok=True)

    default_mic = _PACKAGE_ROOT / "data" / "MIC.csv"
    mic_csv = Path(args.mic_csv).expanduser().resolve() if args.mic_csv else default_mic

    base_prob_summary = _collect_base_prob_summary(experiment_dir, args.dataset, args.split)
    base_prob_out = output_dir / "base_prob_summary.csv"
    base_prob_summary.to_csv(base_prob_out, index=False, encoding="utf-8-sig")

    mic_long = _load_mic_long(mic_csv)

    if base_prob_summary.empty:
        print(f"[warn] no base_prob records found under {experiment_dir / 'analysis'}")
        print(f"[done] wrote {base_prob_out}")
        return

    merged = base_prob_summary.merge(
        mic_long,
        how="inner",
        on=["strain_id", "drug"],
    )
    merged = merged[
        np.isfinite(pd.to_numeric(merged["base_prob"], errors="coerce"))
        & np.isfinite(pd.to_numeric(merged["mic_value"], errors="coerce"))
    ].copy()

    merged_out = output_dir / "base_prob_with_mic.csv"
    merged.to_csv(merged_out, index=False, encoding="utf-8-sig")

    plot_paths = _plot_violin_per_drug(merged, output_dir)

    print(f"[done] wrote {base_prob_out}")
    print(f"[done] wrote {merged_out}")
    print(f"[info] base_prob rows={len(base_prob_summary)}, matched_with_mic={len(merged)}")
    print(f"[info] drugs_matched={merged['drug'].nunique() if not merged.empty else 0}")
    for p in plot_paths:
        print(f"[done] wrote {p}")


if __name__ == "__main__":
    main()

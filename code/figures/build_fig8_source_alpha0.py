#!/usr/bin/env python
"""Rebuild article/figures/fig8_who_grade_source_data.csv from the JOINT all-data
interpretability analysis (development + PRJEB2138, frozen alpha=0 model).

The WHO-grade concordance is computed over the joint per-strain mutation
importance tables (analyze_who_joint), so the figure matches the manuscript text
(Spearman rho = -0.273, p<1e-30, n=2234) and Supplementary Table S12.

Scope = the 10 headline drugs (AMK CPM EMB INH LFX MFX OFX PZA RIF SM). Filter:
  who_matched == True ; who_rank in {1..5} ; finite mean_abs_single_importance ; count >= 10.
No silent fallbacks: required columns/rows asserted; a mismatch against the verified
joint alpha=0 numbers raises.
"""
import sys
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.stats import spearmanr

PKG_ROOT = Path(__file__).resolve().parents[2]
A0_CSV = PKG_ROOT / "results/fullaf/analyze_who_joint/who_single_importance_final_all.csv"
OUT = PKG_ROOT / "results/figures/fig8_who_grade_source_data.csv"
HEAD10 = ["AMK", "CPM", "EMB", "INH", "LFX", "MFX", "OFX", "PZA", "RIF", "SM"]
PUB_SCHEMA = ["panel", "drug", "gene_name", "site_label", "who_rank",
              "carrier_count", "mean_abs_single_importance"]
EXPECTED_N = 2234
EXPECTED_RHO = -0.2730


def main():
    if not A0_CSV.is_file():
        raise FileNotFoundError(f"alpha=0 analyze_who output not found: {A0_CSV}")
    df = pd.read_csv(A0_CSV)
    need = {"drug", "gene_name", "site_label", "who_rank", "count",
            "mean_abs_single_importance", "who_matched"}
    missing = need - set(df.columns)
    if missing:
        raise ValueError(f"{A0_CSV} missing columns: {sorted(missing)}")

    matched = df["who_matched"].astype(str).str.strip().str.lower().isin(["true", "1"])
    d = df[matched].copy()
    d["who_rank"] = pd.to_numeric(d["who_rank"], errors="coerce")
    d = d[d["who_rank"].isin([1, 2, 3, 4, 5])]
    d["mean_abs_single_importance"] = pd.to_numeric(d["mean_abs_single_importance"], errors="coerce")
    d = d[np.isfinite(d["mean_abs_single_importance"])]
    d["count"] = pd.to_numeric(d["count"], errors="coerce")
    d = d[d["count"] >= 10]
    d = d[d["drug"].isin(HEAD10)].copy()
    if d.empty:
        raise ValueError("filter produced 0 rows — check alpha=0 analyze_who input.")
    d["who_rank"] = d["who_rank"].astype(int)

    # Sanity: must reproduce the verified joint alpha=0 WHO-grade set (n=2234, rho=-0.2730).
    rho, p = spearmanr(d["mean_abs_single_importance"], d["who_rank"])
    if len(d) != EXPECTED_N:
        raise ValueError(f"expected {EXPECTED_N} events (verified joint alpha0 set), got {len(d)} — drug scope drifted.")
    if abs(rho - EXPECTED_RHO) > 1e-3:
        raise ValueError(f"Spearman rho {rho:.4f} != verified joint alpha0 {EXPECTED_RHO} — inputs changed.")

    out = pd.DataFrame({
        "panel": "A",
        "drug": d["drug"].values,
        "gene_name": d["gene_name"].values,
        "site_label": d["site_label"].values,
        "who_rank": d["who_rank"].values,
        "carrier_count": d["count"].astype(int).values,
        "mean_abs_single_importance": d["mean_abs_single_importance"].values,
    })[PUB_SCHEMA]
    out.to_csv(OUT, index=False, encoding="utf-8")
    print(f"[ok] wrote {OUT}  (n={len(out)} events, 10 drugs, rho={rho:+.4f} p={p:.2e})")
    print(f"     Fig 8 reflects the final alpha=0 model (WHO-grade concordance, post-hoc).")


if __name__ == "__main__":
    sys.exit(main())

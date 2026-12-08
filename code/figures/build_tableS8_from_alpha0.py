#!/usr/bin/env python3
"""Regenerate Supplementary Table S7 (paired per-sample bootstrap AUROC deltas)
from the alpha=0 final-model reviewer output, so the committed table matches the
alpha=0 numbers already cited in the manuscript (line 55) and Table 4 / TableS6.

Source (produced by scripts/r7_alpha0_paired_delta_driver.py, seed 42, 10000 iters):
  article/supplementary/_source_data/paired_delta_auroc_by_drug.csv
  article/supplementary/_source_data/paired_delta_auroc_macro.csv

Output (exact committed layout):
  article/supplementary/TableS7_paired_delta_auroc.csv

Transformation is purely structural (no recompute):
  by-drug: rename `drug`->`level`, drop `label_mismatch`
  macro:   level=MACRO, empty n/n_R/n_S, map macro_auroc_* -> auroc_*, macro_delta -> delta
"""
import csv
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
SRC = ROOT / "results" / "supplementary" / "_source_data"
BY_DRUG = SRC / "paired_delta_auroc_by_drug.csv"
MACRO = SRC / "paired_delta_auroc_macro.csv"
OUT = ROOT / "results" / "supplementary" / "TableS7_paired_delta_auroc.csv"

COMMENT = ("# Table S8 | Paired per-sample bootstrap of AUROC differences "
           "(TB-MutFormer minus baseline) on PRJEB2138. 10,000 resamples, seed 42. "
           "'level'=drug for per-drug rows, 'MACRO' for macro-average. "
           "Final model: codon-position-fixed 10-drug fulltrain.")
HEADER = ["level", "baseline", "n", "n_R", "n_S", "auroc_TBGF", "auroc_baseline",
          "delta", "delta_ci_low", "delta_ci_high", "p_two_sided", "ci_excludes_0"]


def main() -> None:
    rows = []
    with BY_DRUG.open(newline="") as f:
        for r in csv.DictReader(f):
            rows.append([
                r["drug"], r["baseline"], r["n"], r["n_R"], r["n_S"],
                r["auroc_TBGF"], r["auroc_baseline"], r["delta"],
                r["delta_ci_low"], r["delta_ci_high"], r["p_two_sided"], r["ci_excludes_0"],
            ])
    with MACRO.open(newline="") as f:
        for r in csv.DictReader(f):
            rows.append([
                "MACRO", r["baseline"], "", "", "",
                r["macro_auroc_TBGF"], r["macro_auroc_baseline"], r["macro_delta"],
                r["delta_ci_low"], r["delta_ci_high"], r["p_two_sided"], r["ci_excludes_0"],
            ])
    with OUT.open("w", newline="") as f:
        w = csv.writer(f, quoting=csv.QUOTE_MINIMAL)
        w.writerow([COMMENT])
        w.writerow(HEADER)
        w.writerows(rows)
    print(f"Wrote {OUT} ({len(rows)} data rows)")


if __name__ == "__main__":
    main()

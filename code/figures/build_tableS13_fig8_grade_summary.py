#!/usr/bin/env python3
"""Build Supplementary Table S13: Figure-8 per-WHO-grade importance summary.

TB-MutFormer's final model is alpha=0 (no WHO loss weighting); the WHO catalogue
is used only for post-hoc evidence-grade stratification, never in training.
This table quantifies the Figure-8 consistency between single-mutation importance
(post-training counterfactual ablation, WHO-independent) and the WHO v2 catalogue
confidence grade.

Reads Figure 8 source data directly (article/figures/fig8_who_grade_source_data.csv,
which is the published, canonical event set: WHO-matched, who_rank in 1..5, finite
importance, carrier_count >= 10, 2191 events) and reports, per grade:
  - n_events
  - mean absolute single-mutation importance +/- SE
  - Spearman rho of importance vs who_rank (negative rho = higher grade -> higher
    importance, since grade 1 is the highest evidence tier).

Output: article/supplementary/TableS12_fig8_who_grade_monotonicity_alpha0.csv
"""
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

REPO = Path(__file__).resolve().parents[2]
SRC = REPO / "results/figures/fig8_who_grade_source_data.csv"
OUT = REPO / "results/supplementary/TableS12_fig8_who_grade_monotonicity_alpha0.csv"

# WHO v2 catalogue confidence grades (must match scripts/RFigScr/make_fig6_composite.R;
# make_fig8_who_grade.R archived 2026-09-01 as a dead-figure generator)
GRADE_LABEL = {
    1: "1 Assoc-R",
    2: "2 Assoc-R (interim)",
    3: "3 Uncertain",
    4: "4 Not-assoc (interim)",
    5: "5 Not-assoc",
}


def main() -> None:
    src = pd.read_csv(SRC)
    sub = src.dropna(subset=["who_rank", "mean_abs_single_importance"]).copy()
    sub["who_rank"] = sub["who_rank"].astype(int)

    rows = []
    for r in sorted(sub["who_rank"].unique()):
        s = sub.loc[sub["who_rank"] == r, "mean_abs_single_importance"]
        rows.append(
            {
                "who_rank": r,
                "who_grade": GRADE_LABEL[r],
                "n_events": len(s),
                "mean_abs_importance": round(float(s.mean()), 6),
                "se": round(float(s.std(ddof=1) / np.sqrt(len(s))), 6),
            }
        )

    rho, p = stats.spearmanr(sub["who_rank"], sub["mean_abs_single_importance"])
    rows.append(
        {
            "who_rank": "SPEARMAN",
            "who_grade": f"rho={rho:.4f}; p={p:.2e}; n={len(sub)}",
            "n_events": len(sub),
            "mean_abs_importance": round(float(rho), 6),
            "se": "",
        }
    )

    tab = pd.DataFrame(rows)
    OUT.parent.mkdir(parents=True, exist_ok=True)
    tab.to_csv(OUT, index=False)
    print(f"[TableS12] wrote {OUT}")
    print(tab.to_string(index=False))
    print(f"[TableS12] Spearman rho={rho:.4f}, p={p:.2e}, n={len(sub)}")


if __name__ == "__main__":
    main()

#!/usr/bin/env python3
"""Write the retrained five-fold MD-CNN AUROCs into the five-fold comparison table and the baseline per-fold CSV.
"""
from __future__ import annotations

import csv
import json
import random
import statistics
from pathlib import Path

HERE = Path(__file__).resolve().parent
PKG = Path(__file__).resolve().parents[4]
CV = PKG / "results" / "baseline" / "mdcnn_retrained_cv"
BASE_CSV = PKG / "results" / "baseline" / "baseline_5fold_auroc_comparing3.csv"
S13 = PKG / "results" / "supplementary" / "TableS13_5fold_cv_auroc_comparison.csv"
SEED, N_BOOT = 42, 10000
DRUGS = ["AMK", "CPM", "EMB", "INH", "LFX", "MFX", "OFX", "PZA", "RIF", "SM"]


def summarize(vals: list[float]) -> tuple[float, float, float]:
    random.seed(SEED)
    bs = sorted(statistics.mean(random.choices(vals, k=len(vals)))
                for _ in range(N_BOOT))
    lo = int(round(0.025 * (N_BOOT - 1)))
    hi = int(round(0.975 * (N_BOOT - 1)))
    return (round(statistics.mean(vals), 3), round(bs[lo], 3), round(bs[hi], 3))


def main() -> None:
    val: dict[str, list[float]] = {}
    tra: dict[str, list[float]] = {}
    for d in DRUGS:
        v, t = [], []
        for f in range(1, 6):
            rec = json.loads((CV / f"{d}_fold{f}.json").read_text())
            v.append(rec["auroc"])
            if "auroc_train" in rec:
                t.append(rec["auroc_train"])
        assert len(v) == 5, (d, len(v))
        val[d], tra[d] = v, t

    print("retrained MD-CNN five-fold validation AUROC (per fold):")
    for d in DRUGS:
        print(f"  {d}: " + " ".join(f"{x:.3f}" for x in val[d]))

    # ---- TableS13 ----
    rows = list(csv.DictReader(open(S13, encoding="utf-8-sig")))
    cols = list(rows[0].keys())
    md_pts = []
    for r in rows:
        drug = r["drug"]
        if drug == "Macro-average":
            n = len(md_pts)
            r["MD-CNN"] = f"{sum(p[0] for p in md_pts) / n:.3f}"
            r["MDCNN_95CI_low"] = f"{sum(p[1] for p in md_pts) / n:.3f}"
            r["MDCNN_95CI_high"] = f"{sum(p[2] for p in md_pts) / n:.3f}"
            continue
        m, lo, hi = summarize(val[drug])
        md_pts.append((m, lo, hi))
        r["MD-CNN"], r["MDCNN_95CI_low"], r["MDCNN_95CI_high"] = \
            f"{m:.3f}", f"{lo:.3f}", f"{hi:.3f}"
    with open(S13, "w", newline="", encoding="utf-8-sig") as f:
        w = csv.DictWriter(f, fieldnames=cols)
        w.writeheader()
        w.writerows(rows)
    print(f"\nupdated {S13.name} (MD-CNN columns from the retrained five-fold models)")

    with open(BASE_CSV, encoding="utf-8-sig") as f:
        brows = list(csv.DictReader(f))
    keep = [r for r in brows if r["tool_key"] != "md-cnn"]
    add = []
    for d in DRUGS:
        for f in range(1, 6):
            add.append({"tool_key": "md-cnn", "tool_label": "MD-CNN",
                        "split": "train", "fold": str(f), "drug": d,
                        "auroc": f"{tra[d][f - 1]:.6f}" if tra[d] else ""})
            add.append({"tool_key": "md-cnn", "tool_label": "MD-CNN",
                        "split": "val", "fold": str(f), "drug": d,
                        "auroc": f"{val[d][f - 1]:.6f}"})
    out = keep + add
    with open(BASE_CSV, "w", newline="", encoding="utf-8-sig") as f:
        w = csv.DictWriter(f, fieldnames=list(brows[0].keys()))
        w.writeheader()
        w.writerows(out)
    print(f"updated {BASE_CSV.name} (md-cnn rows from the retrained five-fold models, "
          f"{len(add)}  rows; missing train values {sum(1 for r in add if not r['auroc'])})")


if __name__ == "__main__":
    main()

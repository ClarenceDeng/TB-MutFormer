#!/usr/bin/env python3
"""Rebuild Supplementary Tables S1 and S2 from the r7 α=0 five-fold CV.

Identical logic to the comparing_3 builder; only the source experiment changes to
the FINAL α=0 5-fold CV (experiments/r7_noWHOweight_alpha0_0712/{fullaf,afge75}_5fold).
S1/S2 are the main-text supplementary tables and therefore track the final (α=0)
model. WHO loss weighting is disabled (α=0) in the final model; WHO is used only
for post-hoc grade concordance (Supplementary Table S13).

S1 (per-drug, two variants, 7 clinical metrics): value = 5-fold val mean,
   parentheses = fold min-max range.
S2 (five-fold stability): AUROC & F1 mean/min/max, with a `variant` column for both
   full-AF and AF>=75%, train and val.
"""
from __future__ import annotations
import csv, os, statistics as st
from pathlib import Path

ROOT = str(Path(__file__).resolve().parents[2])
BASE = f"{ROOT}/results"
OUT = f"{ROOT}/results/supplementary"
VARIANTS = [("fullaf_5fold", "full-AF (main model)"),
            ("afge75_5fold", "AF>=75%")]
DRUGS_S1 = ["INH", "RIF", "EMB", "PZA", "AMK", "KAN", "LFX", "MFX", "OFX", "SM",
            "ETO", "PTO", "CPM", "BDQ", "CFZ", "DLM", "LZD", "PAS"]
DRUGS_S2 = ["INH", "RIF", "EMB", "PZA", "AMK", "KAN", "CPM", "LFX", "MFX", "OFX",
            "SM", "ETO", "PTO", "BDQ", "CFZ", "DLM", "LZD", "PAS"]
S1_METRICS = [("auroc", "AUROC"), ("acc", "ACC"), ("pre", "PRE"),
              ("rec", "SEN"), ("f1", "F1"), ("spe", "SPE"), ("npv", "NPV")]


def _num(x):
    try:
        return float(x)
    except (TypeError, ValueError):
        return None


def load_variant(variant_dir):
    out = {}
    for d in set(DRUGS_S1) | set(DRUGS_S2):
        fp = f"{BASE}/{variant_dir}/metrics/{d}.csv"
        if not os.path.exists(fp):
            out[d] = None
            continue
        recs = list(csv.DictReader(open(fp)))
        r = {}
        for split in ("train", "val"):
            sub = [x for x in recs if x.get("split") == split]
            r[split] = {m: [_num(x.get(m)) for x in sub if _num(x.get(m)) is not None]
                        for m in ("auroc", "acc", "pre", "rec", "f1", "spe", "npv")}
        out[d] = r
    return out


def fmt(mean, lo, hi):
    return f"{mean:.3f} ({lo:.3f}-{hi:.3f})"


def build_s1(data_by_variant):
    header = ["variant", "drug"] + [f"{lab} (5-fold val mean; fold min-max)"
                                    for _, lab in S1_METRICS]
    rows = [header]
    for variant_dir, variant_label in VARIANTS:
        data = data_by_variant[variant_dir]
        for d in DRUGS_S1:
            if not data.get(d):
                continue
            row = [variant_label, d]
            for key, _ in S1_METRICS:
                v = data[d]["val"][key]
                row.append("-" if not v else fmt(st.mean(v), min(v), max(v)))
            rows.append(row)
    with open(f"{OUT}/TableS1_per_drug_metrics_2variants.csv", "w", newline="") as f:
        csv.writer(f).writerows(rows)
    print(f"S1 written: {len(rows)-1} data rows")


def build_s2(data_by_variant):
    header = ["variant", "drug", "split", "n_folds",
              "AUROC_mean", "AUROC_min", "AUROC_max",
              "F1_mean", "F1_min", "F1_max"]
    rows = [header]
    for variant_dir, variant_label in VARIANTS:
        data = data_by_variant[variant_dir]
        for d in DRUGS_S2:
            if not data.get(d):
                continue
            for split in ("train", "val"):
                au = data[d][split]["auroc"]
                f1 = data[d][split]["f1"]
                if not au:
                    continue
                rows.append([
                    variant_label, d, split, len(au),
                    f"{st.mean(au):.3f}", f"{min(au):.3f}", f"{max(au):.3f}",
                    f"{st.mean(f1):.3f}" if f1 else "-",
                    f"{min(f1):.3f}" if f1 else "-",
                    f"{max(f1):.3f}" if f1 else "-",
                ])
    with open(f"{OUT}/TableS2_5fold_cv_metrics.csv", "w", newline="") as f:
        csv.writer(f).writerows(rows)
    print(f"S2 written: {len(rows)-1} data rows")


def main():
    data_by_variant = {vd: load_variant(vd) for vd, _ in VARIANTS}
    build_s1(data_by_variant)
    build_s2(data_by_variant)


if __name__ == "__main__":
    main()

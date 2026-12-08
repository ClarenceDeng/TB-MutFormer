#!/usr/bin/env python3
"""Stage r7 α=0 five-fold CV metrics for the Figure 3 variant comparison.

α=0 twin of build_fig3_variant_staging_comparing3.py. Identical logic; only the
source experiment changes: reads the FINAL α=0 5-fold CV
(experiments/r7_noWHOweight_alpha0_0712/{fullaf,afge75}_5fold) instead of the
comparing_3 α=2 5-fold. The comparing_3 builder is retained as the α=2
weighting-ablation record.

Aggregates the 5 validation folds into the pipeline `test` slot (train folds ->
`train`); value = 5-fold val mean, ci_low/ci_high = fold min/max (same basis as
Table S2). Panel A (AF distribution) is a pure dataset property (independent of α
and the codon-fix), sourced from the valid comparing_3 staging copy.
"""
from __future__ import annotations
import csv, os, shutil, statistics as st
from pathlib import Path

ROOT = str(Path(__file__).resolve().parents[2])
BASE = f"{ROOT}/results"
STAGE = f"{BASE}/_fig3_variant_staging"
# r7 α=0 5-fold dir  ->  pipeline variant key
SRC_TO_KEY = [("fullaf_5fold", "noaf_fullaf"), ("afge75_5fold", "noaf_afge75")]
# AF-distribution fallback (dataset property; identical bytes, valid-experiment source)
AF_FALLBACK_DIR = (f"{ROOT}/results/comparing_3_exps_260712/_fig3_variant_staging/"
                   "noaf_fullaf/analysis_performance_comparison_r")
AF_FALLBACK_FILES = [
    "fig_perf02_variant_comparison_af_hist_source_data.csv",
    "fig_perf02_variant_comparison_af_summary_source_data.csv",
]
METRICS = ["auroc", "acc", "pre", "rec", "f1", "spe", "npv"]
OUT_COLS = (["timestamp", "drug", "dataset", "split"]
            + [c for m in METRICS for c in (m, f"{m}_ci_low", f"{m}_ci_high")])


def _num(x):
    try:
        return float(x)
    except (TypeError, ValueError):
        return None


def aggregate(src_dir):
    mdir = f"{BASE}/{src_dir}/metrics"
    out = {}
    for fn in sorted(os.listdir(mdir)):
        if not fn.endswith(".csv"):
            continue
        drug = fn[:-4]
        recs = [r for r in csv.DictReader(open(f"{mdir}/{fn}"))
                if r.get("dataset") == "final"]
        drug_out = {}
        for cv_split, out_split in (("train", "train"), ("val", "test")):
            sub = [r for r in recs if r.get("split") == cv_split]
            if not sub:
                continue
            agg = {}
            for m in METRICS:
                vals = [_num(r.get(m)) for r in sub]
                vals = [v for v in vals if v is not None]
                if vals:
                    agg[m] = (st.mean(vals), min(vals), max(vals))
            drug_out[out_split] = agg
        if drug_out:
            out[drug] = drug_out
    return out


def write_variant(key, agg):
    mdir = f"{STAGE}/{key}/metrics"
    os.makedirs(mdir, exist_ok=True)
    for drug, splits in agg.items():
        with open(f"{mdir}/{drug}.csv", "w", newline="") as fh:
            w = csv.DictWriter(fh, fieldnames=OUT_COLS)
            w.writeheader()
            for split, agg_m in splits.items():
                row = {"timestamp": "", "drug": drug, "dataset": "final",
                       "split": split}
                for m in METRICS:
                    if m in agg_m:
                        mean, lo, hi = agg_m[m]
                        row[m] = f"{mean:.6f}"
                        row[f"{m}_ci_low"] = f"{lo:.6f}"
                        row[f"{m}_ci_high"] = f"{hi:.6f}"
                    else:
                        row[m] = row[f"{m}_ci_low"] = row[f"{m}_ci_high"] = ""
                w.writerow(row)


def main():
    if os.path.exists(STAGE):
        shutil.rmtree(STAGE)
    for src_dir, key in SRC_TO_KEY:
        agg = aggregate(src_dir)
        write_variant(key, agg)
        print(f"{key}: {len(agg)} drugs staged from {src_dir}")
    out_dir = f"{STAGE}/noaf_fullaf/analysis_performance_comparison_r"
    os.makedirs(out_dir, exist_ok=True)
    for f in AF_FALLBACK_FILES:
        shutil.copy(f"{AF_FALLBACK_DIR}/{f}", f"{out_dir}/{f}")
    print(f"AF fallback copied to {out_dir}")
    print(f"STAGE={STAGE}")


if __name__ == "__main__":
    main()

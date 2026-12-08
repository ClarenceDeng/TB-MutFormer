#!/usr/bin/env python3
"""Rebuild Supplementary Table S14: development-cohort 5-fold validation AUROC.

TB-MutFormer (full-AF main model and AF>=75% input variant) vs MD-CNN,
TB-Profiler, WHO-v2, on the development cohort's 5-fold validation folds.

Sources (all on the same 5 folds, alpha=0 final model r7_noWHOweight_alpha0_0712):
  TB-MutFormer fullaf : fullaf_5fold/metrics/{DRUG}.csv       (per-fold val AUROC)
  TB-MutFormer afge75 : afge75_5fold/metrics/{DRUG}.csv       (per-fold val AUROC)
  baselines           : baseline/baseline_5fold_auroc_comparing3.csv (per-fold val AUROC)

Each cell: mean of the 5 validation-fold AUROCs; 95% CI = 2.5/97.5 percentiles
of 10,000 resamples (seed 42) of the 5 folds (same convention for every column).
Macro-average = arithmetic mean of per-drug AUROCs (WHO-v2 over 9 drugs;
all others over 10 drugs; macro CI = mean of per-drug CI bounds, labelled
as approximate).
"""
import csv, os, random, statistics
from pathlib import Path

PKG_ROOT = Path(__file__).resolve().parents[2]
ROOT = str(PKG_ROOT)
EXP = f"{PKG_ROOT}/results"
DRUGS = ["AMK", "CPM", "EMB", "INH", "LFX", "MFX", "OFX", "PZA", "RIF", "SM"]
OUT = f"{ROOT}/results/supplementary/TableS13_5fold_cv_auroc_comparison.csv"
SEED = 42
N_BOOT = 10000

HEADER = ["drug",
          "TB-MutFormer-fullAF", "fullAF_95CI_low", "fullAF_95CI_high",
          "TB-MutFormer-afge75", "afge75_95CI_low", "afge75_95CI_high",
          "MD-CNN", "MDCNN_95CI_low", "MDCNN_95CI_high",
          "TB-Profiler", "TBProf_95CI_low", "TBProf_95CI_high",
          "WHO-v2", "WHOv2_95CI_low", "WHOv2_95CI_high"]


def _load_val_folds(path, key):
    """Return the 5 validation-fold AUROC values from a metrics CSV."""
    with open(path, encoding="utf-8-sig") as f:
        rows = list(csv.DictReader(f))
    vals = [float(r["auroc"]) for r in rows if r.get("split") == "val"]
    if len(vals) != 5:
        raise ValueError(f"{key}: expected 5 val folds, got {len(vals)} from {path}")
    return vals


def baseline_folds(tool_key, drug):
    path = f"{ROOT}/results/baseline/baseline_5fold_auroc_comparing3.csv"
    with open(path, encoding="utf-8-sig") as f:
        rows = list(csv.DictReader(f))
    vals = [float(r["auroc"]) for r in rows
            if r["tool_key"] == tool_key and r["drug"] == drug and r["split"] == "val"]
    if len(vals) != 5:
        raise ValueError(f"{tool_key} {drug}: expected 5 val folds, got {len(vals)}")
    return vals


def summarize(vals):
    """Mean of 5 folds + bootstrap 95% CI (seed 42)."""
    random.seed(SEED)
    bs = sorted(statistics.mean(random.choices(vals, k=5)) for _ in range(N_BOOT))
    return (round(statistics.mean(vals), 3),
            round(bs[250], 3),
            round(bs[9749], 3))


def macro(points):
    """Arithmetic mean of per-drug point AUROCs and approximate CI bounds."""
    n = len(points)
    return (round(sum(p[0] for p in points) / n, 3),
            round(sum(p[1] for p in points) / n, 3),
            round(sum(p[2] for p in points) / n, 3))


rows = []
fa_pts, ag_pts, md_pts, tp_pts, wv_pts = [], [], [], [], []
for drug in DRUGS:
    fa = summarize(_load_val_folds(f"{EXP}/fullaf_5fold/metrics/{drug}.csv", f"fullaf {drug}"))
    ag = summarize(_load_val_folds(f"{EXP}/afge75_5fold/metrics/{drug}.csv", f"afge75 {drug}"))
    md = summarize(baseline_folds("md-cnn", drug))
    tp = summarize(baseline_folds("tb-profiler", drug))
    wv = summarize(baseline_folds("who-v2", drug)) if drug != "OFX" else None
    fa_pts.append(fa); ag_pts.append(ag); md_pts.append(md); tp_pts.append(tp)
    # WHO-v2: reported for 9 drugs (OFX excluded, no external-grade output)
    if wv is not None:
        wv_pts.append(wv)
    rows.append([
        drug,
        f"{fa[0]:.3f}", f"{fa[1]:.3f}", f"{fa[2]:.3f}",
        f"{ag[0]:.3f}", f"{ag[1]:.3f}", f"{ag[2]:.3f}",
        f"{md[0]:.3f}", f"{md[1]:.3f}", f"{md[2]:.3f}",
        f"{tp[0]:.3f}", f"{tp[1]:.3f}", f"{tp[2]:.3f}",
        f"{wv[0]:.3f}" if drug != "OFX" else "", f"{wv[1]:.3f}" if drug != "OFX" else "",
        f"{wv[2]:.3f}" if drug != "OFX" else "",
    ])

# Macro rows
fm, am, mm, tm, wm = macro(fa_pts), macro(ag_pts), macro(md_pts), macro(tp_pts), macro(wv_pts)
rows.append([
    "Macro-average",
    f"{fm[0]:.3f}", f"{fm[1]:.3f}", f"{fm[2]:.3f}",
    f"{am[0]:.3f}", f"{am[1]:.3f}", f"{am[2]:.3f}",
    f"{mm[0]:.3f}", f"{mm[1]:.3f}", f"{mm[2]:.3f}",
    f"{tm[0]:.3f}", f"{tm[1]:.3f}", f"{tm[2]:.3f}",
    f"{wm[0]:.3f}", f"{wm[1]:.3f}", f"{wm[2]:.3f}",
])

with open(OUT, "w", newline="", encoding="utf-8") as f:
    w = csv.writer(f)
    w.writerow(HEADER)
    w.writerows(rows)

print(f"wrote {OUT}")
print(f"Macro  fullAF {fm[0]:.3f}  afge75 {am[0]:.3f}  MD-CNN {mm[0]:.3f}  "
      f"TB-Profiler {tm[0]:.3f}  WHO-v2 {wm[0]:.3f}")

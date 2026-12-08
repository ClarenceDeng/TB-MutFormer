#!/usr/bin/env python3
"""Build Supplementary Table S15: PRJEB2138 external AUROC, fullAF vs AF>=75%.

Sources (both alpha=0 final-model external evals):
  experiments/r7_noWHOweight_alpha0_0712/external_eval_PRJEB2138/fullaf/<drug>/<drug>.csv
  experiments/r7_noWHOweight_alpha0_0712/external_eval_PRJEB2138/afge75/<drug>/<drug>.csv
Each row carries auroc / auroc_ci_low / auroc_ci_high (bootstrap 95% CI).
Macro average = mean of the per-drug point AUROCs; macro CI = mean of the
per-drug CI bounds (approximation, labeled as such).
"""
import csv, os
from pathlib import Path

PKG_ROOT = Path(__file__).resolve().parents[2]
ROOT = str(PKG_ROOT)
EXT = f"{PKG_ROOT}/results/external_eval_PRJEB2138"
DRUGS = ["AMK", "CPM", "EMB", "INH", "LFX", "MFX", "OFX", "PZA", "RIF", "SM"]
OUT = f"{ROOT}/results/supplementary/TableS14_external_fullaf_vs_afge75.csv"


def load(drug, variant):
    p = f"{EXT}/{variant}/{drug}/{drug}.csv"
    if not os.path.exists(p):
        raise FileNotFoundError(f"missing external eval: {p}")
    with open(p) as f:
        rows = list(csv.DictReader(f))
    if len(rows) != 1:
        raise ValueError(f"expected 1 row in {p}, got {len(rows)}")
    r = rows[0]

    # sample count comes from the per-strain predictions CSV
    import glob
    preds = glob.glob(f"{EXT}/{variant}/{drug}/{drug}_*predictions.csv")
    n = 0
    if preds:
        with open(preds[0]) as f:
            n = sum(1 for _ in csv.DictReader(f))
    return {
        "auroc": float(r["auroc"]),
        "lo": float(r["auroc_ci_low"]),
        "hi": float(r["auroc_ci_high"]),
        "n": n,
    }


def macro(stat, variant):
    return sum(load(d, variant)[stat] for d in DRUGS) / len(DRUGS)


header = ["Drug", "n_external",
          "AUROC_fullAF", "CI95_fullAF",
          "AUROC_AFge75", "CI95_AFge75",
          "Delta_AUROC_fullAF_minus_afge75"]
rows_out = []
for d in DRUGS:
    f = load(d, "fullaf")
    a = load(d, "afge75")
    n = f["n"] or a["n"]
    rows_out.append([
        d, str(n),
        f"{f['auroc']:.4f}", f"[{f['lo']:.4f}, {f['hi']:.4f}]",
        f"{a['auroc']:.4f}", f"[{a['lo']:.4f}, {a['hi']:.4f}]",
        f"{f['auroc'] - a['auroc']:+.4f}",
    ])

# Macro average (approximate CI = mean of per-drug bounds)
fm, am = macro("auroc", "fullaf"), macro("auroc", "afge75")
rows_out.append([
    "Macro average", "",
    f"{fm:.4f}", f"[{macro('lo','fullaf'):.4f}, {macro('hi','fullaf'):.4f}]",
    f"{am:.4f}", f"[{macro('lo','afge75'):.4f}, {macro('hi','afge75'):.4f}]",
    f"{fm - am:+.4f}",
])

with open(OUT, "w", newline="") as f:
    w = csv.writer(f)
    w.writerow(header)
    w.writerows(rows_out)
print(f"wrote {OUT}")
print(f"  macro fullAF {fm:.4f} vs afge75 {am:.4f} (delta {fm-am:+.4f})")
print("  per-drug deltas:", ", ".join(
    f"{d}:{load(d,'fullaf')['auroc']-load(d,'afge75')['auroc']:+.4f}" for d in DRUGS))

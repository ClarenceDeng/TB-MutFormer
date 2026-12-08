#!/usr/bin/env python3
"""Paired per-sample bootstrap of AUROC differences (TBGeneFormer vs baselines).

Addresses reviewer P0.1: the headline "outperforms MD-CNN" rested on a
0.857 vs 0.838 macro-average with no test of the difference, and all Table 4
per-drug 95% CIs overlap. This script computes, on the SAME PRJEB2138 strains,
the paired difference in AUROC (Delta = AUROC_TBGF - AUROC_baseline) per drug
and for the macro-average, with a paired bootstrap 95% CI and two-sided p-value.

Paired = resample strains (with replacement) ONCE per iteration and recompute
BOTH models' AUROC on the same resampled set, so the sampling noise shared by
the two models cancels. This is the correct unit for a head-to-head comparison
and is far more powerful than comparing two independently-bootstrapped CIs.

Inputs (no retraining):
  - TBGF external per-sample preds:
      experiments/comparing_3_exps_260712/external_eval_PRJEB2138/fullaf/<DRUG>/<DRUG>_final_*_predictions.csv
      cols: strain_id,label,prediction,prob_resistant
  - Baseline long preds:
      baseline/external_PRJEB2138/baseline_external_predictions_long.csv
      cols: model,Run,drug,true_label,predicted_score,predicted_label,prediction_available

Outputs -> article/reviewer_response/
  - paired_delta_auroc_by_drug.csv
  - paired_delta_auroc_macro.csv
"""
from __future__ import annotations
import csv, glob, os
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
TBGF_DIR = f"{ROOT}/results/external_eval_PRJEB2138/fullaf"
BASELINE_LONG = f"{ROOT}/results/baseline/external_PRJEB2138/baseline_external_predictions_long.csv"
OUT = f"{ROOT}/results/reviewer_response"
os.makedirs(OUT, exist_ok=True)

DRUGS = ["AMK", "CPM", "EMB", "INH", "LFX", "MFX", "OFX", "PZA", "RIF", "SM"]
BASELINES = ["MDCNN", "TB-Profiler", "WHO v2"]
N_BOOT = 10000
SEED = 42


def fast_auroc(y: np.ndarray, s: np.ndarray) -> float:
    """Rank-based AUROC with tie handling (Mann-Whitney U)."""
    n_pos = int(y.sum())
    n_neg = int(len(y) - n_pos)
    if n_pos == 0 or n_neg == 0:
        return np.nan
    order = np.argsort(s, kind="mergesort")
    s_sorted = s[order]
    # average ranks with ties
    ranks = np.empty(len(s), dtype=float)
    i = 0
    N = len(s)
    while i < N:
        j = i
        while j < N and s_sorted[j] == s_sorted[i]:
            j += 1
        ranks[i:j] = (i + 1 + j) / 2.0
        i = j
    y_sorted = y[order]
    sum_pos = ranks[y_sorted == 1].sum()
    return (sum_pos - n_pos * (n_pos + 1) / 2.0) / (n_pos * n_neg)


def load_tbgf(drug: str):
    fps = glob.glob(f"{TBGF_DIR}/{drug}/{drug}_final_*_predictions.csv")
    if not fps:
        return {}
    rows = list(csv.DictReader(open(sorted(fps)[-1], encoding="utf-8-sig")))
    out = {}
    for r in rows:
        try:
            y = int(r["label"])
        except (ValueError, KeyError):
            continue
        if y in (0, 1):
            out[r["strain_id"]] = (y, float(r["prob_resistant"]))
    return out


def load_baselines():
    rows = list(csv.DictReader(open(BASELINE_LONG, encoding="utf-8-sig")))
    data = {b: {d: {} for d in DRUGS} for b in BASELINES}
    for r in rows:
        m = r["model"]
        if m not in BASELINES:
            continue
        d = r["drug"]
        if d not in DRUGS:
            continue
        if r["prediction_available"] != "True":
            continue
        sc = r["predicted_score"]
        if sc in ("", "NA", "nan", "None"):
            continue
        try:
            y = int(float(r["true_label"]))
            s = float(sc)
        except ValueError:
            continue
        if y in (0, 1):
            data[m][d][r["Run"]] = (y, s)
    return data


def paired_delta(y, s_tb, s_bl, rng, n_boot=N_BOOT):
    """Return (delta_point, ci_low, ci_high, p_two_sided, auroc_tb, auroc_bl)."""
    a_tb = fast_auroc(y, s_tb)
    a_bl = fast_auroc(y, s_bl)
    delta0 = a_tb - a_bl
    n = len(y)
    deltas = np.empty(n_boot, dtype=float)
    k = 0
    for b in range(n_boot):
        idx = rng.integers(0, n, size=n)
        yb = y[idx]
        if yb.sum() == 0 or yb.sum() == n:
            continue
        d = fast_auroc(yb, s_tb[idx]) - fast_auroc(yb, s_bl[idx])
        deltas[k] = d
        k += 1
    deltas = deltas[:k]
    lo, hi = np.percentile(deltas, [2.5, 97.5])
    # two-sided bootstrap p: proportion of resamples on the opposite side of 0
    p = 2.0 * min((deltas <= 0).mean(), (deltas >= 0).mean())
    p = min(1.0, p)
    return delta0, lo, hi, p, a_tb, a_bl


def main():
    rng = np.random.default_rng(SEED)
    baselines = load_baselines()
    tbgf = {d: load_tbgf(d) for d in DRUGS}

    by_drug_rows = []
    # store per-drug paired deltas for macro aggregation (per baseline)
    macro_store = {b: [] for b in BASELINES}

    for d in DRUGS:
        tb = tbgf[d]
        for b in BASELINES:
            bl = baselines[b][d]
            common = sorted(set(tb) & set(bl))
            if not common:
                continue
            y = np.array([tb[c][0] for c in common], dtype=int)
            # sanity: labels must agree between sources
            y_bl = np.array([bl[c][0] for c in common], dtype=int)
            n_mismatch = int((y != y_bl).sum())
            s_tb = np.array([tb[c][1] for c in common], dtype=float)
            s_bl = np.array([bl[c][1] for c in common], dtype=float)
            delta0, lo, hi, p, a_tb, a_bl = paired_delta(y, s_tb, s_bl, rng)
            sig = "yes" if (lo > 0 or hi < 0) else "no"
            by_drug_rows.append({
                "drug": d, "baseline": b, "n": len(common),
                "n_R": int(y.sum()), "n_S": int((y == 0).sum()),
                "label_mismatch": n_mismatch,
                "auroc_TBGF": round(a_tb, 4), "auroc_baseline": round(a_bl, 4),
                "delta": round(delta0, 4),
                "delta_ci_low": round(lo, 4), "delta_ci_high": round(hi, 4),
                "p_two_sided": round(p, 4), "ci_excludes_0": sig,
            })
            macro_store[b].append((d, y, s_tb, s_bl))

    with open(f"{OUT}/paired_delta_auroc_by_drug.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(by_drug_rows[0].keys()))
        w.writeheader(); w.writerows(by_drug_rows)

    # Macro paired delta: mean over drugs of the paired per-drug bootstrap
    # (resample within each drug, average the per-drug deltas each iteration)
    macro_rows = []
    for b in BASELINES:
        items = macro_store[b]
        if not items:
            continue
        drugs_used = [it[0] for it in items]
        macro_tb = np.mean([fast_auroc(it[1], it[2]) for it in items])
        macro_bl = np.mean([fast_auroc(it[1], it[3]) for it in items])
        d0 = macro_tb - macro_bl
        boots = np.empty(N_BOOT, dtype=float)
        k = 0
        for _ in range(N_BOOT):
            per = []
            ok = True
            for (_, y, s_tb, s_bl) in items:
                n = len(y)
                idx = rng.integers(0, n, size=n)
                yb = y[idx]
                if yb.sum() == 0 or yb.sum() == n:
                    ok = False; break
                per.append(fast_auroc(yb, s_tb[idx]) - fast_auroc(yb, s_bl[idx]))
            if not ok:
                continue
            boots[k] = np.mean(per); k += 1
        boots = boots[:k]
        lo, hi = np.percentile(boots, [2.5, 97.5])
        p = min(1.0, 2.0 * min((boots <= 0).mean(), (boots >= 0).mean()))
        macro_rows.append({
            "baseline": b, "n_drugs": len(items), "drugs": ";".join(drugs_used),
            "macro_auroc_TBGF": round(macro_tb, 4),
            "macro_auroc_baseline": round(macro_bl, 4),
            "macro_delta": round(d0, 4),
            "delta_ci_low": round(lo, 4), "delta_ci_high": round(hi, 4),
            "p_two_sided": round(p, 4),
            "ci_excludes_0": "yes" if (lo > 0 or hi < 0) else "no",
        })

    with open(f"{OUT}/paired_delta_auroc_macro.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(macro_rows[0].keys()))
        w.writeheader(); w.writerows(macro_rows)

    # console summary
    print("=== Paired Delta AUROC vs MDCNN (per drug) ===")
    for r in by_drug_rows:
        if r["baseline"] == "MDCNN":
            print(f"{r['drug']:>4}  dAUROC={r['delta']:+.4f} "
                  f"[{r['delta_ci_low']:+.4f},{r['delta_ci_high']:+.4f}] "
                  f"p={r['p_two_sided']:.3f} sig={r['ci_excludes_0']}")
    print("\n=== Macro paired delta ===")
    for r in macro_rows:
        print(f"vs {r['baseline']:>12}: dMacro={r['macro_delta']:+.4f} "
              f"[{r['delta_ci_low']:+.4f},{r['delta_ci_high']:+.4f}] "
              f"p={r['p_two_sided']:.3f} sig={r['ci_excludes_0']} "
              f"(n_drugs={r['n_drugs']})")


if __name__ == "__main__":
    main()

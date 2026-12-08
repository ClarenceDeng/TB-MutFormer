#!/usr/bin/env python3
"""Paired per-sample bootstrap of AUROC differences, TB-MutFormer minus retrained MD-CNN, on PRJEB2138 (10,000 resamples, seed 42).
"""
from __future__ import annotations

import csv
import glob
import json
from pathlib import Path

import numpy as np
import pandas as pd

PKG = Path(__file__).resolve().parents[4]
TBGF_DIR = PKG / "results" / "external_eval_PRJEB2138" / "fullaf"
OUT = PKG / "results" / "baseline" / "mdcnn_retrained"
DRUGS = ["AMK", "CPM", "EMB", "INH", "LFX", "MFX", "OFX", "PZA", "RIF", "SM"]
N_BOOT, SEED = 10000, 42


def fast_auroc(y: np.ndarray, s: np.ndarray) -> float:
    n_pos = int(y.sum()); n_neg = int(len(y) - n_pos)
    if n_pos == 0 or n_neg == 0:
        return float("nan")
    order = np.argsort(s, kind="mergesort")
    s_sorted = s[order]
    ranks = np.empty(len(s), dtype=float)
    i, N = 0, len(s)
    while i < N:
        j = i
        while j < N and s_sorted[j] == s_sorted[i]:
            j += 1
        ranks[i:j] = (i + 1 + j) / 2.0
        i = j
    y_sorted = y[order]
    return (ranks[y_sorted == 1].sum() - n_pos * (n_pos + 1) / 2.0) / (n_pos * n_neg)


def load_tbgf(drug: str) -> dict:
    fps = glob.glob(str(TBGF_DIR / drug / f"{drug}_final_*_predictions.csv"))
    if not fps:
        return {}
    out = {}
    for r in csv.DictReader(open(sorted(fps)[-1], encoding="utf-8-sig")):
        try:
            y = int(r["label"])
        except (ValueError, KeyError):
            continue
        if y in (0, 1):
            out[r["strain_id"]] = (y, float(r["prob_resistant"]))
    return out


def paired_delta(y, s_tb, s_bl, rng):
    a_tb, a_bl = fast_auroc(y, s_tb), fast_auroc(y, s_bl)
    d0 = a_tb - a_bl
    n = len(y)
    deltas = []
    for _ in range(N_BOOT):
        idx = rng.integers(0, n, size=n)
        yb = y[idx]
        if yb.sum() == 0 or yb.sum() == n:
            continue
        deltas.append(fast_auroc(yb, s_tb[idx]) - fast_auroc(yb, s_bl[idx]))
    deltas = np.array(deltas)
    lo, hi = np.percentile(deltas, [2.5, 97.5])
    p = min(1.0, 2.0 * min((deltas <= 0).mean(), (deltas >= 0).mean()))
    return d0, lo, hi, p, a_tb, a_bl


BASELINES = {
    "retrained": ("pred_mdcnnA_external_2138.csv", "MDCNN-retrained", "paired_delta_vs_mdcnn_retrained.csv"),
    "published": ("pred_mdcnn_official_external_2138.csv", "MDCNN-published", "paired_delta_vs_mdcnn_published.csv"),
}


def main() -> None:
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--baseline", choices=sorted(BASELINES), default="retrained")
    which = ap.parse_args().baseline
    pred_csv, label, out_csv = BASELINES[which]
    rng = np.random.default_rng(SEED)
    retr = pd.read_csv(OUT / pred_csv).set_index("Run")
    NAME = {"RIFAMPICIN": "RIF", "ISONIAZID": "INH", "PYRAZINAMIDE": "PZA",
            "ETHAMBUTOL": "EMB", "STREPTOMYCIN": "SM", "LEVOFLOXACIN": "LFX",
            "CAPREOMYCIN": "CPM", "AMIKACIN": "AMK", "MOXIFLOXACIN": "MFX",
            "OFLOXACIN": "OFX", "KANAMYCIN": "KAN", "ETHIONAMIDE": "ETO",
            "CIPROFLOXACIN": "CIP"}
    retr = retr.rename(columns=NAME)

    rows = []
    macro_tb, macro_bl = [], []
    macro_items = []
    for d in DRUGS:
        tb = load_tbgf(d)
        if not tb:
            print(f"  [skip] {d}: no TB-MutFormer predictions")
            continue
        common = [k for k in tb if k in retr.index and not pd.isna(retr.loc[k, d])]
        if len(common) < 20:
            continue
        y = np.array([tb[k][0] for k in common])
        s_tb = np.array([tb[k][1] for k in common])
        s_bl = retr.loc[common, d].values.astype(float)
        d0, lo, hi, p, a_tb, a_bl = paired_delta(y, s_tb, s_bl, rng)
        rows.append({"level": d, "baseline": label, "n": len(y),
                     "n_R": int(y.sum()), "n_S": int((y == 0).sum()),
                     "auroc_TBMF": round(a_tb, 4), "auroc_baseline": round(a_bl, 4),
                     "delta": round(d0, 4), "ci_low": round(lo, 4),
                     "ci_high": round(hi, 4), "p": round(p, 4),
                     "ci_excludes_0": "yes" if lo > 0 or hi < 0 else "no"})
        macro_tb.append(a_tb); macro_bl.append(a_bl)
        macro_items.append((d, y, s_tb, s_bl))
        print(f"  {d}: n={len(y):3d}  TBGF={a_tb:.4f}  MDCNN-A'={a_bl:.4f}  "
              f"Δ={d0:+.4f} [{lo:+.4f},{hi:+.4f}] p={p:.4f}")

    mt = float(np.mean(macro_tb)); mb = float(np.mean(macro_bl))
    boots, k = np.empty(N_BOOT), 0
    for _ in range(N_BOOT):
        per, ok = [], True
        for _, y, s_tb, s_bl in macro_items:
            n = len(y)
            idx = rng.integers(0, n, size=n)
            yb = y[idx]
            if yb.sum() == 0 or yb.sum() == n:
                ok = False
                break
            per.append(fast_auroc(yb, s_tb[idx]) - fast_auroc(yb, s_bl[idx]))
        if not ok:
            continue
        boots[k] = float(np.mean(per)); k += 1
    boots = boots[:k]
    mlo, mhi = np.percentile(boots, [2.5, 97.5])
    mp = min(1.0, 2.0 * min((boots <= 0).mean(), (boots >= 0).mean()))
    print(f"\nmacro: TBGF={mt:.4f}  MDCNN-A'={mb:.4f}  Δ={mt-mb:+.4f} "
          f"[{mlo:+.4f},{mhi:+.4f}]  p={mp:.4f}")
    rows.append({"level": "MACRO", "baseline": label, "n": "",
                 "n_R": "", "n_S": "", "auroc_TBMF": round(mt, 4),
                 "auroc_baseline": round(mb, 4), "delta": round(mt - mb, 4),
                 "ci_low": round(float(mlo), 4), "ci_high": round(float(mhi), 4),
                 "p": round(float(mp), 4),
                 "ci_excludes_0": "yes" if mlo > 0 or mhi < 0 else "no"})
    df = pd.DataFrame(rows)
    df.to_csv(OUT / out_csv, index=False)
    if which == "retrained":
        (OUT / "paired_delta_summary.json").write_text(json.dumps({
        "method": "paired per-sample bootstrap, 10000 resamples, seed 42",
        "baseline": "MD-CNN retrained on the 24,906-strain development cohort (A′-TBGF)",
        "macro_TBMF": round(mt, 4), "macro_MDCNN_retrained": round(mb, 4),
        "macro_delta": round(mt - mb, 4),
        "macro_ci_low": round(float(mlo), 4), "macro_ci_high": round(float(mhi), 4),
        "macro_p": round(float(mp), 4),
        "n_drugs": len(macro_tb),
    }, ensure_ascii=False, indent=2))
    print(f"\nwrote {OUT / out_csv}")


if __name__ == "__main__":
    main()

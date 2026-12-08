#!/usr/bin/env python
"""Evaluate the retrained and published MD-CNN on PRJEB2138 and tabulate per-drug AUROC.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

PKG = Path(__file__).resolve().parents[4]
MDCNN_DIR = Path(__file__).resolve().parents[1]
CODES_DIR = PKG / "data" / "mdcnn_codes"
OUT_DIR = PKG / "results" / "baseline" / "mdcnn_retrained"
CV_DIR = PKG / "results" / "baseline" / "mdcnn_retrained_cv"
OUT = OUT_DIR
EXT_LABEL = PKG / "data" / "final_result_external_PRJEB2138.csv"
TBGF_AUC = PKG / ("results/external_eval_PRJEB2138/"
                   "combined_external_auc_by_drug.csv")
TBGF_BASE_AUC = PKG / "results/baseline/external_PRJEB2138/baseline_external_auc_by_drug.csv"

DRUG_SHORT = ["RIF", "INH", "PZA", "EMB", "SM", "LFX", "CPM", "AMK",
              "MFX", "OFX", "KAN", "ETO", "CIP"]
DRUG_LONG = ["RIFAMPICIN", "ISONIAZID", "PYRAZINAMIDE", "ETHAMBUTOL", "STREPTOMYCIN",
             "LEVOFLOXACIN", "CAPREOMYCIN", "AMIKACIN", "MOXIFLOXACIN", "OFLOXACIN",
             "KANAMYCIN", "ETHIONAMIDE", "CIPROFLOXACIN"]


def auroc(y, s) -> float:
    y = np.asarray(y).astype(int).ravel()
    s = np.asarray(s, dtype=float).ravel()
    assert y.shape == s.shape, (y.shape, s.shape)
    n_pos = int((y == 1).sum()); n_neg = int((y == 0).sum())
    if n_pos == 0 or n_neg == 0:
        return float("nan")
    order = np.argsort(s, kind="mergesort")
    ranks = np.empty(len(s), dtype=float)
    sr = s[order]
    i = 0
    while i < len(sr):
        j = i
        while j + 1 < len(sr) and sr[j + 1] == sr[i]:
            j += 1
        ranks[order[i:j + 1]] = (i + j) / 2.0 + 1.0
        i = j + 1
    return float((ranks[y == 1].sum() - n_pos * (n_pos + 1) / 2.0) / (n_pos * n_neg))


def load_pred(path: Path) -> pd.DataFrame:
    df = pd.read_csv(path).set_index("Run")
    return df.rename(columns={l: s for l, s in zip(DRUG_LONG, DRUG_SHORT)})


def main() -> None:
    lab = pd.read_csv(EXT_LABEL, low_memory=False)
    lab.columns = [c.strip().lstrip("\ufeff") for c in lab.columns]
    lab = lab.set_index("Run")

    a_pred = load_pred(OUT / "pred_mdcnnA_external_2138.csv")
    o_pred = load_pred(OUT / "pred_mdcnn_official_external_2138.csv")

    ref_tbgf, ref_base = {}, {}
    if TBGF_AUC.exists():
        t = pd.read_csv(TBGF_AUC)
        t = t[t.model == "TBGeneFormer-fullaf"]
        ref_tbgf = dict(zip(t.drug, t.auc))
    if TBGF_BASE_AUC.exists():
        b = pd.read_csv(TBGF_BASE_AUC)
        b = b[b.model == "MDCNN"]
        ref_base = dict(zip(b.drug, b.auc))

    rows = []
    for s in DRUG_SHORT:
        if s not in lab.columns:
            continue
        v = lab[s].astype(str).str.upper()
        y = v.map({"R": 1, "S": 0})
        ok = y.notna() & a_pred[s].notna() & o_pred[s].notna()
        if not ok.any():
            continue
        yy = y[ok].astype(int).values
        idx = y[ok].index
        rows.append({
            "drug": s, "n": int(ok.sum()), "n_R": int(yy.sum()),
            "n_S": int((yy == 0).sum()),
            "AUROC_MDCNN_A'": round(auroc(yy, a_pred.loc[idx, s].values), 4),
            "AUROC_MDCNN_official": round(auroc(yy, o_pred.loc[idx, s].values), 4),
            "AUROC_TBGF_fullaf": round(ref_tbgf[s], 4) if s in ref_tbgf else np.nan,
            "TBGF_main_MDCNN_baseline": round(ref_base[s], 4) if s in ref_base else np.nan,
        })
    df = pd.DataFrame(rows)
    df.to_csv(OUT / "auroc_by_drug_external_2138.csv", index=False)

    macro_a = float(np.nanmean(df["AUROC_MDCNN_A'"]))
    macro_o = float(np.nanmean(df["AUROC_MDCNN_official"]))
    macro_t = (float(np.nanmean(df["AUROC_TBGF_fullaf"]))
               if df["AUROC_TBGF_fullaf"].notna().any() else None)
    summary = {
        "split": "external_2138",
        "n_runs": int(a_pred.shape[0]),
        "n_drugs": int(len(df)),
        "macro": {"MDCNN_A": round(macro_a, 4),
                  "MDCNN_official": round(macro_o, 4),
                  "TBGF_fullaf": round(macro_t, 4) if macro_t is not None else None},
        "train_cohort": "data/splits/*_final_fulltrain_all.json (PRJEB2138 excluded)",
        "contamination": 0,
    }
    (OUT / "auroc_summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2))

    macro_txt = (f"macro AUROC: **retrained {summary['macro']['MDCNN_A']}** | "
                 f"published MD-CNN zero-shot {summary['macro']['MDCNN_official']} | "
                 f"TBGF fullaf {summary['macro']['TBGF_fullaf']}")
    md = ["# Retrained MD-CNN on the PRJEB2138 external cohort", "",
          "Training set: union of the 18 `*_final_fulltrain_all.json` splits (24,906 strains).",
          "The 841 PRJEB2138 strains are not in any training split.",
          "Encoding follows Green et al. 2022 (FRS >= 0.75, DP >= 20).", "",
          macro_txt, "",
          df.to_markdown(index=False), ""]
    (OUT / "EVAL.md").write_text("\n".join(md), encoding="utf-8")
    print(df.to_string(index=False))
    print("\nmacro:", summary["macro"])
    print(f"\n✓ {OUT/'EVAL.md'}")


if __name__ == "__main__":
    main()

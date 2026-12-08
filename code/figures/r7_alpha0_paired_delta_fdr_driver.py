#!/usr/bin/env python3
"""Apply the R9 BH-FDR correction (reviewer_paired_delta_fdr.bh_fdr, verbatim)
to the alpha=0 per-drug paired-delta table, so the manuscript can cite
alpha=0 global/family q-values for LFX & PZA vs MD-CNN.

Reuses the exact bh_fdr() from code/figures/reviewer_paired_delta_fdr.py; only the
input/output paths are repointed to the alpha0 directory. No resampling.
"""
from __future__ import annotations
import csv, importlib.util, os
from pathlib import Path

PKG_ROOT = Path(__file__).resolve().parents[2]
ROOT = str(PKG_ROOT)
IN = f"{ROOT}/results/reviewer_response/alpha0/paired_delta_auroc_by_drug.csv"
OUT = f"{ROOT}/results/reviewer_response/alpha0/paired_delta_auroc_by_drug_fdr.csv"

spec = importlib.util.spec_from_file_location(
    "rpdf", PKG_ROOT / "code" / "figures" / "reviewer_paired_delta_fdr.py")
rpdf = importlib.util.module_from_spec(spec)
spec.loader.exec_module(rpdf)
bh_fdr = rpdf.bh_fdr


def main():
    rows = list(csv.DictReader(open(IN, encoding="utf-8-sig")))
    for r in rows:
        r["p_two_sided"] = float(r["p_two_sided"])

    q_global = bh_fdr([r["p_two_sided"] for r in rows])
    for r, q in zip(rows, q_global):
        r["q_global_BH"] = round(q, 4)

    fams = {}
    for i, r in enumerate(rows):
        fams.setdefault(r["baseline"], []).append(i)
    for b, idxs in fams.items():
        qf = bh_fdr([rows[i]["p_two_sided"] for i in idxs])
        for i, q in zip(idxs, qf):
            rows[i]["q_family_BH"] = round(q, 4)

    for r in rows:
        r["sig_q_global<0.05"] = "yes" if r["q_global_BH"] < 0.05 else "no"
        r["sig_q_family<0.05"] = "yes" if r["q_family_BH"] < 0.05 else "no"

    fields = list(rows[0].keys())
    with open(OUT, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader(); w.writerows(rows)

    n = len(rows)
    n_raw = sum(1 for r in rows if r["p_two_sided"] < 0.05)
    n_qg = sum(1 for r in rows if r["q_global_BH"] < 0.05)
    n_qf = sum(1 for r in rows if r["q_family_BH"] < 0.05)
    print(f"[alpha0] Total per-drug tests: {n}")
    print(f"  raw p<0.05       : {n_raw}")
    print(f"  BH q_global<0.05 : {n_qg}")
    print(f"  BH q_family<0.05 : {n_qf}")
    print("\n=== MDCNN family, LFX/PZA (manuscript cites q_global) ===")
    for r in rows:
        if r["baseline"] == "MDCNN" and r["drug"] in ("LFX", "PZA"):
            print(f"{r['drug']:>4}  d={float(r['delta']):+.4f} p={r['p_two_sided']:.4f} "
                  f"q_global={r['q_global_BH']:.4f} q_family={r['q_family_BH']:.4f}")
    print("\n=== all survivors q_global<0.05 ===")
    for r in sorted(rows, key=lambda r: (r["baseline"], r["q_global_BH"])):
        if r["q_global_BH"] < 0.05:
            print(f"{r['baseline']:>12} {r['drug']:>4}  d={float(r['delta']):+.4f} "
                  f"p={r['p_two_sided']:.4f} q_g={r['q_global_BH']:.4f}")
    print(f"\nWrote {OUT}")


if __name__ == "__main__":
    main()

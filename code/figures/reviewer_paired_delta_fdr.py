#!/usr/bin/env python3
"""R9: Benjamini-Hochberg FDR correction over the 30 per-drug paired-delta tests.

The reviewer panel flagged that paired_delta_auroc_by_drug.csv reports 30
per-drug head-to-head comparisons (10 drugs x 3 baselines) with UNCORRECTED
two-sided bootstrap p-values, then narrates the "significant" ones. With 30
tests at alpha=0.05 we expect ~1.5 false positives by chance, so the raw
per-drug significance calls are anti-conservative for multiplicity.

This script applies BH-FDR:
  - globally over all 30 tests, and
  - within each baseline family (10 tests each),
so the manuscript can report q-values instead of raw p. No retraining, no
resampling: it only re-reads the existing point p-values.

Input : article/reviewer_response/paired_delta_auroc_by_drug.csv
Output: article/reviewer_response/paired_delta_auroc_by_drug_fdr.csv
        + console summary of what survives q<0.05 / q<0.10.
"""
from __future__ import annotations
from pathlib import Path
import csv, os

ROOT = str(Path(__file__).resolve().parents[2])
IN = f"{ROOT}/results/reviewer_response/paired_delta_auroc_by_drug.csv"
OUT = f"{ROOT}/results/reviewer_response/paired_delta_auroc_by_drug_fdr.csv"


def bh_fdr(pvals):
    """Benjamini-Hochberg step-up q-values. Returns list aligned to input order."""
    n = len(pvals)
    order = sorted(range(n), key=lambda i: pvals[i])
    q = [0.0] * n
    prev = 1.0
    # step-up from largest p to smallest, enforcing monotonicity
    for rank in range(n, 0, -1):
        i = order[rank - 1]
        val = pvals[i] * n / rank
        prev = min(prev, val)
        q[i] = min(prev, 1.0)
    return q


def main():
    rows = list(csv.DictReader(open(IN, encoding="utf-8-sig")))
    for r in rows:
        r["p_two_sided"] = float(r["p_two_sided"])

    # global BH over all tests
    q_global = bh_fdr([r["p_two_sided"] for r in rows])
    for r, q in zip(rows, q_global):
        r["q_global_BH"] = round(q, 4)

    # per-baseline-family BH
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
    print(f"Total per-drug tests: {n}")
    print(f"  raw p<0.05          : {n_raw}")
    print(f"  BH q_global<0.05    : {n_qg}")
    print(f"  BH q_family<0.05    : {n_qf}")
    print("\n=== survivors (q_global<0.05), by baseline ===")
    for r in sorted(rows, key=lambda r: (r["baseline"], r["q_global_BH"])):
        if r["q_global_BH"] < 0.05:
            print(f"{r['baseline']:>12} {r['drug']:>4}  d={float(r['delta']):+.4f} "
                  f"p={r['p_two_sided']:.4f} q_g={r['q_global_BH']:.4f} q_fam={r['q_family_BH']:.4f}")
    print("\n=== raw-sig but LOST after global FDR ===")
    for r in sorted(rows, key=lambda r: (r["baseline"], r["drug"])):
        if r["p_two_sided"] < 0.05 and r["q_global_BH"] >= 0.05:
            print(f"{r['baseline']:>12} {r['drug']:>4}  d={float(r['delta']):+.4f} "
                  f"p={r['p_two_sided']:.4f} q_g={r['q_global_BH']:.4f}")
    print(f"\nWrote {OUT}")


if __name__ == "__main__":
    main()

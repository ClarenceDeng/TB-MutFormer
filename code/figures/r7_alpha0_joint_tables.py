#!/usr/bin/env python3
"""Regenerate main-text Tables 1–3 from the joint all-data α=0 candidate analysis.

Source: experiments/r7_noWHOweight_alpha0_0712/fullaf/
        analyze_noval_joint_all_data/candidate_mutations_all.csv
  (development + PRJEB2138 independent external test, post-hoc attribution on the
   frozen α=0 model; each candidate row carries cohort columns.)

Rules reflected in the current TB-MutFormer_NM manuscript and supplementary-table legends:
  Table 1: non-core catalog (who_rank not in {1,2}) AND |z_MH| >= 2 AND n_carrier >= 5
           AND novel_gene_mutation=1 (credible set); per-drug rank by
           mean_signed_importance among the credible set.
  Table 2: non-core AND mean_signed_importance > 0.2 AND n_carrier < 5 AND
           novel_gene_mutation=1, excluding Table-1 sites; per-drug top-5.
  Table 3: non-core AND mean_signed_importance < -0.2 (negative direction),
           per-drug top-N by |mean_signed_importance|.

MH stats (OR/z/q) are population-cooccurrence statistics and are recomputed on the
joint universe. `cohort_replicated` marks candidates observed in both development
and PRJEB2138. WHO loss weighting is disabled (α=0); WHO is used only for
non-core catalog exclusion.
"""
from __future__ import annotations

import argparse
import csv
import json
from collections import Counter
from pathlib import Path
from typing import Any, Dict, List, Tuple

ROOT = Path(__file__).resolve().parents[2]
EXP = ROOT / "results/fullaf"
JOINT_NOVAL_CSV = EXP / "analyze_noval_joint_all_data/candidate_mutations_all.csv"

HEADLINE10 = {"AMK", "CPM", "EMB", "INH", "LFX", "MFX", "OFX", "PZA", "RIF", "SM"}
TABLE1_SITES = {
    ("AMK", "embB:p.Cys361Ser"), ("CPM", "rpoB:p.His445Arg"),
    ("INH", "ahpC:c.-57C>T"), ("INH", "ahpC:c.-77T>G"),
    ("INH", "ahpC:c.-54C>T"), ("PZA", "Rv3008:c.-229A>C"),
}
TOPN = 5


def num(x: Any) -> float:
    try:
        return float(x)
    except (TypeError, ValueError):
        return float("nan")


def who_core(r: Dict[str, Any]) -> bool:
    return str(r.get("who_rank", "")).strip() in ("1", "2", "1.0", "2.0")


def truthy(r: Dict[str, Any], k: str) -> bool:
    return str(r.get(k, "")).strip().lower() in ("1", "true", "yes", "1.0")


def hgvs(r: Dict[str, Any]) -> str:
    sl = str(r.get("site_label", "")).strip()
    return sl.split(":", 1)[1] if ":" in sl else sl


def load_rows(csv_path: Path) -> List[Dict[str, Any]]:
    if not csv_path.is_file():
        raise FileNotFoundError(f"joint candidate table not found: {csv_path}")
    with open(csv_path, encoding="utf-8-sig") as f:
        return list(csv.DictReader(f))


def table1_rows(rows: List[Dict[str, Any]]) -> Tuple[List[Dict[str, Any]], Dict[str, int]]:
    def credible(r):
        return ((not who_core(r)) and abs(num(r.get("mh_z"))) >= 2
                and num(r.get("n_carrier")) >= 5 and truthy(r, "novel_gene_mutation"))
    bydrug: Dict[str, List[Dict[str, Any]]] = {}
    for r in rows:
        if r.get("drug") in HEADLINE10 and credible(r):
            bydrug.setdefault(str(r["drug"]), []).append(r)
    credible_sizes = {d: len(v) for d, v in bydrug.items()}
    out: List[Dict[str, Any]] = []
    for drug, site in TABLE1_SITES:
        dd = sorted(bydrug.get(drug, []),
                    key=lambda r: num(r.get("mean_signed_importance")), reverse=True)
        N = len(dd)
        row = next((r for r in dd if str(r.get("site_label")) == site), None)
        if row is None:
            out.append({"drug": drug, "site": site, "present": False})
            continue
        rank = next((i for i, r in enumerate(dd, 1) if str(r.get("site_label")) == site), None)
        out.append({
            "drug": drug,
            "site_label": site,
            "gene_name": row.get("gene_name", ""),
            "mutation": hgvs(row),
            "present": True,
            "mean_signed_importance": num(row.get("mean_signed_importance")),
            "credible_rank": rank,
            "credible_N": N,
            "n_carrier": int(num(row.get("n_carrier"))),
            "n_carrier_development": int(num(row.get("n_carrier_development", 0))),
            "n_carrier_external": int(num(row.get("n_carrier_external", 0))),
            "cohort_replicated": truthy(row, "cohort_replicated"),
            "n_total": int(num(row.get("n_total"))),
            "mh_common_or": num(row.get("mh_common_or")),
            "mh_z": num(row.get("mh_z")),
        })
    return out, credible_sizes


def table2_rows(rows: List[Dict[str, Any]]) -> List[Tuple[Any, ...]]:
    def keep(r):
        return (r.get("drug") in HEADLINE10 and (not who_core(r))
                and num(r.get("mean_signed_importance")) > 0.2
                and num(r.get("n_carrier")) < 5 and truthy(r, "novel_gene_mutation")
                and (r.get("drug"), str(r.get("site_label"))) not in TABLE1_SITES)
    hits = [r for r in rows if keep(r)]
    bydrug: Dict[str, List[Dict[str, Any]]] = {}
    for r in hits:
        bydrug.setdefault(str(r["drug"]), []).append(r)
    out: List[Tuple[Any, ...]] = []
    for drug in sorted(bydrug):
        dd = sorted(bydrug[drug], key=lambda r: num(r.get("mean_signed_importance")), reverse=True)
        for rank, r in enumerate(dd[:TOPN], 1):
            out.append((drug, rank, r.get("gene_name"), hgvs(r),
                        num(r.get("mean_signed_importance")), int(num(r.get("n_carrier"))),
                        int(num(r.get("n_carrier_external", 0))),
                        truthy(r, "cohort_replicated"),
                        abs(num(r.get("mh_z")))))
    return out


def table3_rows(rows: List[Dict[str, Any]]) -> List[Tuple[Any, ...]]:
    def keep(r):
        return (r.get("drug") in HEADLINE10 and (not who_core(r))
                and num(r.get("mean_signed_importance")) < -0.2)
    hits = [r for r in rows if keep(r)]
    bydrug: Dict[str, List[Dict[str, Any]]] = {}
    for r in hits:
        bydrug.setdefault(str(r["drug"]), []).append(r)
    out: List[Tuple[Any, ...]] = []
    for drug in sorted(bydrug):
        dd = sorted(bydrug[drug], key=lambda r: num(r.get("mean_signed_importance")))
        for rank, r in enumerate(dd[:TOPN], 1):
            out.append((drug, rank, r.get("gene_name"), hgvs(r),
                        num(r.get("mean_signed_importance")), int(num(r.get("n_carrier"))),
                        int(num(r.get("n_carrier_external", 0))),
                        truthy(r, "cohort_replicated")))
    return out


def main() -> None:
    parser = argparse.ArgumentParser(description="Rebuild Tables 1–3 from the joint α=0 candidate analysis.")
    parser.add_argument("--candidate_csv", type=str, default=str(JOINT_NOVAL_CSV))
    parser.add_argument("--out_dir", type=str, required=True,
                        help="Output directory for Tables 1-3 (required; no package default).")
    args = parser.parse_args()

    rows = load_rows(Path(args.candidate_csv))
    print(f"[load] joint candidate rows: {len(rows)} from {args.candidate_csv}")

    t1, credible_sizes = table1_rows(rows)
    t2 = table2_rows(rows)
    t3 = table3_rows(rows)

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    t1_path = out_dir / "Table_1_novel_gene_positive_lineage_adjusted_significant.csv"
    with open(t1_path, "w", newline="", encoding="utf-8-sig") as f:
        w = csv.DictWriter(f, fieldnames=list(t1[0].keys()) if t1 else ["drug"])
        w.writeheader()
        for r in t1:
            w.writerow(r)

    t2_path = out_dir / "Table_2_novel_gene_positive_low_support_exploratory.csv"
    with open(t2_path, "w", newline="", encoding="utf-8-sig") as f:
        w = csv.writer(f)
        w.writerow(["drug", "rank", "gene_name", "mutation", "mean_signed_importance",
                    "n_carrier", "n_carrier_external", "cohort_replicated", "abs_mh_z"])
        w.writerows(t2)

    t3_path = out_dir / "Table_3_negative_importance_top5_by_drug.csv"
    with open(t3_path, "w", newline="", encoding="utf-8-sig") as f:
        w = csv.writer(f)
        w.writerow(["drug", "rank", "gene_name", "mutation", "mean_signed_importance",
                    "n_carrier", "n_carrier_external", "cohort_replicated"])
        w.writerows(t3)

    summary = {
        "source": str(Path(args.candidate_csv)),
        "n_candidate_rows": len(rows),
        "table1_credible_set_sizes_by_drug": credible_sizes,
        "table1": t1,
        "n_table2": len(t2),
        "n_table3": len(t3),
        "note": "Joint all-data (development + PRJEB2138) post-hoc attribution on the frozen α=0 model.",
    }
    with open(out_dir / "table123_joint_summary.json", "w", encoding="utf-8") as f:
        json.dump(summary, f, ensure_ascii=False, indent=2)

    print(f"[done] wrote {t1_path}")
    print(f"[done] wrote {t2_path}")
    print(f"[done] wrote {t3_path}")
    print(f"[summary] credible sizes: {credible_sizes}; table2={len(t2)}; table3={len(t3)}")


if __name__ == "__main__":
    main()

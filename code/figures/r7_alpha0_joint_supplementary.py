#!/usr/bin/env python3
"""Recompute Supplementary Tables S9 / S11 / S12 on the JOINT all-data corpus.

Scheme A: PRJEB2138 is an independent external test set. Interpretation is run on
the joint corpus (development + PRJEB2138) with the frozen α=0 model. These three
supplementary tables are recomputed on that joint corpus:
  S9  per-candidate BH q-values (global + per-drug) from the JOINT candidate table
      (analyze_noval_joint_all_data/candidate_mutations_all.csv), which already
      carries joint carrier counts / MH statistics.
  S11 cross-project directional reproducibility for the 6 headline candidates,
      now including PRJEB2138 as an independent project bucket.
  S12 candidate association conditioned on co-resistance, over dev + PRJEB2138
      strains (external strains enter the strata; no training, no model inference).

External strains are read from data/final_result_external_PRJEB2138.csv and grouped
under the project label "PRJEB2138".
"""
from __future__ import annotations

import csv
import glob
import json
import os
from collections import defaultdict
from math import erf, sqrt
from pathlib import Path
from typing import Any, Dict, List, Optional, Set, Tuple

import numpy as np
import pandas as pd
from scipy.stats import norm

ROOT = str(Path(__file__).resolve().parents[2])
EXP = f"{ROOT}/results/fullaf"
SAMPLES = f"{ROOT}/data/final_processed_input_rebuilt/samples"
DEV_CSV = f"{ROOT}/data/final_result.csv"
EXT_CSV = f"{ROOT}/data/final_result_external_PRJEB2138.csv"
JOINT_CAND_CSV = f"{EXP}/analyze_noval_joint_all_data/candidate_mutations_all.csv"
OUT_SUPP = f"{ROOT}/results/supplementary"

# Current manuscript Table 1 (6 candidates); confounder anchors per S12.
HEADLINE6 = [
    ("AMK", "embB", "embB:p.Cys361Ser", ["RIF", "INH"]),
    ("CPM", "rpoB", "rpoB:p.His445Arg", ["INH", "EMB"]),
    ("INH", "ahpC", "ahpC:c.-57C>T", ["RIF"]),
    ("INH", "ahpC", "ahpC:c.-77T>G", ["RIF"]),
    ("INH", "ahpC", "ahpC:c.-54C>T", ["RIF"]),
    ("PZA", "Rv3008", "Rv3008:c.-229A>C", ["RIF", "INH"]),
]
GENE_SYNONYMS = {
    "embB": {"embB", "Rv3795"}, "ahpC": {"ahpC", "Rv2428", "oxyR-ahpC"},
    "rpoB": {"rpoB", "Rv0667"}, "Rv0194": {"Rv0194"}, "fabG1": {"fabG1", "Rv1483"},
    "Rv3008": {"Rv3008"},
}
SAMPLE_GENES = set().union(*GENE_SYNONYMS.values())
SITES_NEEDED = {c[2].split(":", 1)[1] for c in HEADLINE6}
COND_DRUGS = sorted({d for c in HEADLINE6 for d in c[3]})
CAND_DRUGS = sorted({c[0] for c in HEADLINE6})
ALL_LABEL_DRUGS = sorted(set(CAND_DRUGS) | set(COND_DRUGS) | {"RIF", "INH", "EMB"})
MIN_CARRIER_PER_PROJECT = 2


# ---------- shared: load dev + external meta ----------
def load_meta() -> Tuple[Dict[str, str], Dict[str, Dict[str, str]], Dict[str, Dict[str, str]]]:
    """Return (strain->project, dev_labels, ext_labels)."""
    proj: Dict[str, str] = {}
    dev_labels: Dict[str, Dict[str, str]] = {}
    rows = list(csv.DictReader(open(DEV_CSV, encoding="utf-8-sig")))
    for r in rows:
        p = r["all_proj"] if (r.get("all_proj") or "").strip() else "CRyPTIC_compendium"
        proj[r["Run"]] = p
        lab = {}
        for d in ALL_LABEL_DRUGS:
            v = (r.get(d) or "").strip().upper()
            if v in ("S", "R"):
                lab[d] = v
        dev_labels[r["Run"]] = lab
    ext_labels: Dict[str, Dict[str, str]] = {}
    if os.path.exists(EXT_CSV):
        erows = list(csv.DictReader(open(EXT_CSV, encoding="utf-8-sig")))
        for r in erows:
            proj[r["Run"]] = "PRJEB2138"
            lab = {}
            for d in ALL_LABEL_DRUGS:
                v = (r.get(d) or "").strip().upper()
                if v in ("S", "R"):
                    lab[d] = v
            ext_labels[r["Run"]] = lab
    return proj, dev_labels, ext_labels


def build_sample_index() -> Dict[str, str]:
    idx: Dict[str, str] = {}
    with os.scandir(SAMPLES) as it:
        for e in it:
            fn = e.name
            if not (fn.startswith("annotated_") and fn.endswith("_reshaped.json")):
                continue
            core = fn[len("annotated_"):-len("_reshaped.json")]
            for suf in ("_var_filtered", "_filtered", "_var"):
                if core.endswith(suf):
                    core = core[: -len(suf)]
                    break
            idx[core] = e.path
    return idx


def strain_carries(strain_id: str, sample_index: Dict[str, str]) -> Set[str]:
    fp = sample_index.get(strain_id)
    if not fp:
        return set()
    try:
        d = json.load(open(fp))
    except Exception:
        return set()
    out: Set[str] = set()
    for g in d.get("genes", []):
        if g.get("gene_name") not in SAMPLE_GENES:
            continue
        for e in g.get("events", []):
            if e.get("event_type") == "wt":
                continue
            lab = e.get("aa_site_label") or ""
            suffix = lab.split(":", 1)[1] if ":" in lab else lab
            if suffix in SITES_NEEDED:
                out.add(suffix)
    return out


def all_meta(proj: Dict[str, str], dev_labels: Dict[str, Dict[str, str]],
             ext_labels: Dict[str, Dict[str, str]]) -> Dict[str, Tuple[str, Dict[str, str]]]:
    """strain -> (project, labels) over dev + external."""
    out: Dict[str, Tuple[str, Dict[str, str]]] = {}
    for sid, lab in dev_labels.items():
        out[sid] = (proj.get(sid, "CRyPTIC_compendium"), lab)
    for sid, lab in ext_labels.items():
        out[sid] = ("PRJEB2138", lab)
    return out


# ---------- S9: BH q-values on the joint candidate table ----------
def bh(pvals: np.ndarray) -> np.ndarray:
    p = np.asarray(pvals, dtype=float)
    n = len(p)
    if n == 0:
        return p
    order = np.argsort(p)
    ranked = p[order]
    q = np.empty(n)
    prev = 1.0
    for i in range(n - 1, -1, -1):
        v = ranked[i] * n / (i + 1)
        prev = min(prev, v)
        q[i] = prev
    out = np.empty(n)
    out[order] = q
    return out


def build_table_s9() -> str:
    df = pd.read_csv(JOINT_CAND_CSV, low_memory=False)
    df["p_two"] = 2 * (1 - norm.cdf(pd.to_numeric(df["mh_z"], errors="coerce").abs()))
    df["q_global"] = bh(df["p_two"].fillna(1.0).to_numpy())
    df["q_perdrug"] = np.nan
    for d, g in df.groupby("drug"):
        df.loc[g.index, "q_perdrug"] = bh(g["p_two"].fillna(1.0).to_numpy())
    rows: List[Dict[str, Any]] = []
    for drug, gene, site, _c in HEADLINE6:
        sub = df[(df["drug"] == drug) & (df["site_label"].astype(str) == site)]
        if sub.empty:
            rows.append({"drug": drug, "mutation": site, "n_carrier": "", "mh_common_or": "",
                         "mh_z": "", "p_two_sided": "", "q_global": "", "q_per_drug": ""})
            continue
        r = sub.iloc[0]
        rows.append({
            "drug": drug, "mutation": site,
            "n_carrier": int(r["n_carrier"]),
            "n_carrier_development": int(r["n_carrier_development"]),
            "n_carrier_external": int(r["n_carrier_external"]),
            "mh_common_or": round(float(r["mh_common_or"]), 3) if pd.notna(r["mh_common_or"]) else "",
            "mh_z": round(float(r["mh_z"]), 3) if pd.notna(r["mh_z"]) else "",
            "p_two_sided": f"{float(r['p_two']):.2e}" if pd.notna(r["p_two"]) else "",
            "q_global": round(float(r["q_global"]), 3),
            "q_per_drug": round(float(r["q_perdrug"]), 3),
            "cohort_replicated": bool(r["cohort_replicated"]),
        })
    path = f"{OUT_SUPP}/TableS8_candidate_multipletesting_FDR_summary.csv"
    with open(path, "w", newline="", encoding="utf-8-sig") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader(); w.writerows(rows)
    print(f"[S9] wrote {path} ({len(rows)} candidates)")
    return path


# ---------- S11: cross-project reproducibility incl. PRJEB2138 ----------
def build_table_s11(proj: Dict[str, str], dev_labels: Dict[str, Dict[str, str]],
                    ext_labels: Dict[str, Dict[str, str]], sample_index: Dict[str, str]) -> str:
    meta = all_meta(proj, dev_labels, ext_labels)
    carriers: Dict[str, Set[str]] = defaultdict(set)
    for sid in meta:
        for site in strain_carries(sid, sample_index):
            carriers[site].add(sid)
    rows_out = []
    for drug, gene, site, _c in HEADLINE6:
        car = carriers.get(site.split(":", 1)[1], set())
        per_proj: Dict[str, Dict[str, int]] = defaultdict(lambda: {"car_R": 0, "car_n": 0, "non_R": 0, "non_n": 0})
        for sid, (p, labels) in meta.items():
            if drug not in labels:
                continue
            is_R = labels[drug] == "R"
            if sid in car:
                per_proj[p]["car_n"] += 1
                per_proj[p]["car_R"] += int(is_R)
            else:
                per_proj[p]["non_n"] += 1
                per_proj[p]["non_R"] += int(is_R)
        evaluable, pos_dir, total_car = [], 0, 0
        for p, c in per_proj.items():
            if c["car_n"] >= MIN_CARRIER_PER_PROJECT and c["non_n"] > 0:
                rd = c["car_R"] / c["car_n"] - c["non_R"] / c["non_n"]
                evaluable.append((p, c["car_n"], round(rd, 3)))
                if rd > 0:
                    pos_dir += 1
                total_car += c["car_n"]
        n_proj = len(evaluable)
        rows_out.append({
            "drug": drug, "gene": gene, "mutation": site,
            "n_projects_with>=2_carriers": n_proj,
            "n_projects_positive_direction": pos_dir,
            "reproducibility": f"{pos_dir}/{n_proj}" if n_proj else "0/0",
            "total_carriers_evaluated": total_car,
            "per_project_riskdiff": "; ".join(f"{p}:n{cn}:rd{rd}" for p, cn, rd in sorted(evaluable, key=lambda x: -x[1])),
        })
    path = f"{OUT_SUPP}/TableS10_candidate_cross_project_reproducibility.csv"
    with open(path, "w", newline="", encoding="utf-8-sig") as f:
        cols = ["drug", "gene", "mutation", "n_projects_with>=2_carriers",
                "n_projects_positive_direction", "reproducibility",
                "total_carriers_evaluated", "per_project_riskdiff"]
        w = csv.DictWriter(f, fieldnames=cols)
        w.writeheader(); w.writerows(rows_out)
    print(f"[S11] wrote {path}")
    for r in rows_out:
        print(f"      {r['drug']:>4} {r['gene']:>6} {r['mutation']:<20} reprod={r['reproducibility']} {r['per_project_riskdiff'][:70]}")
    return path


# ---------- S12: conditional coresistance over dev + external ----------
def z_to_p_two_sided(z: float) -> float:
    return max(min(2.0 * (1.0 - 0.5 * (1.0 + erf(abs(z) / sqrt(2.0)))), 1.0), 0.0)


def rd_or(a: int, b: int, c: int, d: int) -> Tuple[float, float]:
    car_n = a + b; non_n = c + d
    rd = (a / car_n if car_n else float("nan")) - (c / non_n if non_n else float("nan"))
    aa, bb, cc, dd = a + 0.5, b + 0.5, c + 0.5, d + 0.5
    return rd, (aa * dd) / (bb * cc)


def mantel_haenszel(strata: List[Tuple[int, int, int, int]]) -> Tuple[float, float, float, int]:
    num = den = 0.0
    O = E = V = 0.0
    n_used = 0
    for (a, b, c, d) in strata:
        n = a + b + c + d
        if n == 0:
            continue
        car_n = a + b; non_n = c + d
        if car_n == 0 or non_n == 0:
            continue
        num += a * d / n; den += b * c / n
        r1 = a + b; c1 = a + c
        if r1 == 0 or (n - r1) == 0 or c1 == 0 or (n - c1) == 0:
            continue
        O += a; E += r1 * c1 / n
        V += r1 * (n - r1) * c1 * (n - c1) / (n * n * (n - 1))
        n_used += 1
    if den == 0 or n_used == 0:
        return float("nan"), float("nan"), float("nan"), n_used
    z = (O - E) / sqrt(V) if V > 0 else float("nan")
    return num / den, z, z_to_p_two_sided(z), n_used


def build_table_s12(proj: Dict[str, str], dev_labels: Dict[str, Dict[str, str]],
                    ext_labels: Dict[str, Dict[str, str]], sample_index: Dict[str, str]) -> str:
    meta = all_meta(proj, dev_labels, ext_labels)
    carriers: Dict[str, Set[str]] = defaultdict(set)
    for sid in meta:
        for site in strain_carries(sid, sample_index):
            carriers[site].add(sid)
    rows_out = []
    for drug, gene, site, confs in HEADLINE6:
        car = carriers.get(site.split(":", 1)[1], set())
        a = b = c = d = 0
        for sid, (_p, labels) in meta.items():
            if drug not in labels:
                continue
            isR = labels[drug] == "R"
            if sid in car:
                a += int(isR); b += int(not isR)
            else:
                c += int(isR); d += int(not isR)
        rd_c, or_c = rd_or(a, b, c, d)
        for conf in confs:
            strata: List[Tuple[int, int, int, int]] = []
            detail: Dict[str, Tuple[int, int, int, int, float]] = {}
            for lvl in ("S", "R"):
                aa = bb = cc = dd = 0
                for sid, (_p, labels) in meta.items():
                    if drug not in labels or conf not in labels:
                        continue
                    if labels[conf] != lvl:
                        continue
                    isR = labels[drug] == "R"
                    if sid in car:
                        aa += int(isR); bb += int(not isR)
                    else:
                        cc += int(isR); dd += int(not isR)
                strata.append((aa, bb, cc, dd))
                rd_s, _ = rd_or(aa, bb, cc, dd)
                detail[lvl] = (aa, bb, cc, dd, rd_s)
            or_mh, z_mh, p_mh, k = mantel_haenszel(strata)
            aS, bS, cS, dS, rdS = detail["S"]
            aR, bR, cR, dR, rdR = detail["R"]
            car_n_S = aS + bS
            supported_in_S = (car_n_S >= 3) and (rdS == rdS) and (rdS > 0)
            if car_n_S == 0:
                verdict = f"not_testable_in_{conf}-S(no_{conf}-S_carriers)"
            elif supported_in_S:
                verdict = f"independent_signal_in_{conf}-S"
            else:
                verdict = f"no_support_in_{conf}-S(coresist_marker?)"
            rows_out.append({
                "drug": drug, "gene": gene, "mutation": site, "confounder": conf,
                "crude_carrier_R/n": f"{a}/{a+b}", "crude_noncarrier_R/n": f"{c}/{c+d}",
                "RD_crude": round(rd_c, 4), "OR_crude": round(or_c, 3),
                "n_carrier_in_C=S": car_n_S, "carrier_R_in_C=S": aS,
                "RD_in_C=S": round(rdS, 4) if rdS == rdS else "",
                "n_carrier_in_C=R": aR + bR, "carrier_R_in_C=R": aR,
                "RD_in_C=R": round(rdR, 4) if rdR == rdR else "",
                "OR_MH": round(or_mh, 3) if or_mh == or_mh else "",
                "z_MH": round(z_mh, 3) if z_mh == z_mh else "",
                "p_MH": f"{p_mh:.3e}" if p_mh == p_mh else "",
                "n_strata_used": k, "verdict": verdict,
            })
    path = f"{OUT_SUPP}/TableS11_candidate_conditional_coresistance.csv"
    with open(path, "w", newline="", encoding="utf-8-sig") as f:
        cols = list(rows_out[0].keys())
        w = csv.DictWriter(f, fieldnames=cols)
        w.writeheader(); w.writerows(rows_out)
    print(f"[S12] wrote {path}")
    for r in rows_out:
        print(f"      {r['drug']:>4} {r['gene']:>6} {r['mutation']:<20} | cond={r['confounder']:>3} "
              f"RD(C=S)={str(r['RD_in_C=S']):>7}(nCar={r['n_carrier_in_C=S']}) "
              f"z={r['z_MH']} p={r['p_MH']} -> {r['verdict']}")
    return path


def main() -> None:
    os.makedirs(OUT_SUPP, exist_ok=True)
    build_table_s9()
    proj, dev_labels, ext_labels = load_meta()
    sample_index = build_sample_index()
    print(f"[index] {len(sample_index)} sample files; dev={len(dev_labels)} external={len(ext_labels)}", flush=True)
    build_table_s11(proj, dev_labels, ext_labels, sample_index)
    build_table_s12(proj, dev_labels, ext_labels, sample_index)


if __name__ == "__main__":
    main()

#!/usr/bin/env python
"""Encode the development (24,906) and PRJEB2138 (841) runs onto the MD-CNN template and record per-drug training membership.
"""
from __future__ import annotations

import json
import os
import sys
import time
from multiprocessing import Pool
from pathlib import Path

import numpy as np
import pandas as pd

PKG = Path(__file__).resolve().parents[4]
MDCNN_DIR = Path(__file__).resolve().parents[1]
CODES_DIR = PKG / "data" / "mdcnn_codes"
OUT_DIR = PKG / "results" / "baseline" / "mdcnn_retrained"
CV_DIR = PKG / "results" / "baseline" / "mdcnn_retrained_cv"
sys.path.insert(0, str(MDCNN_DIR))

from mdcnn_encode import load_locus_spec                      # noqa: E402
from mdcnn_predict_cohort import (                            # noqa: E402
    PAPER_MIN_DP, PAPER_MIN_FRS, REF_FASTA, _worker_encode, _worker_init,
)

SPLIT_DIR = PKG / "data" / "splits"
EXT_LIST = SPLIT_DIR / "external_runs_PRJEB2138.txt"
DEV_CSV = PKG / "data" / "final_result.csv"


def load_train_runs() -> tuple[list[str], dict[str, list[str]]]:
    per_drug: dict[str, list[str]] = {}
    for f in sorted(SPLIT_DIR.glob("*_final_fulltrain_all.json")):
        drug = f.name.split("_")[0]
        d = json.loads(f.read_text())
        per_drug[drug] = [str(x) for x in d["train"]]
    union: list[str] = []
    seen = set()
    for drug in per_drug:
        for r in per_drug[drug]:
            if r not in seen:
                seen.add(r)
                union.append(r)
    return union, per_drug


def encode(runs: list[str], vcf_index: dict, spec, tag: str) -> np.ndarray:
    out_dir = CODES_DIR
    cache = out_dir / f"{tag}_codes.npy"
    if cache.exists() and np.load(cache, mmap_mode="r").shape[0] == len(runs):
        print(f"  reusing {cache.name}")
        return np.load(cache)
    t0 = time.time()
    tasks = [(r, vcf_index[r], None) for r in runs if r in vcf_index]
    have = [r for r in runs if r in vcf_index]
    arr = np.empty((len(have), int(spec.width.sum())), dtype=np.uint8)
    done = 0
    errs = []
    with Pool(48, initializer=_worker_init,
              initargs=(REF_FASTA, str(MDCNN_DIR / "mdcnn_locus_columns.npz"))) as pool:
        for run, c, err in pool.imap(_worker_encode, tasks, chunksize=16):
            if c is None:
                errs.append((run, err))
            else:
                arr[done] = c
            done += 1
            if done % 5000 == 0:
                print(f"    {done:,}/{len(tasks):,} ({time.time()-t0:.0f}s)", flush=True)
    if errs:
        keep = [i for i, r in enumerate(have) if r not in {e[0] for e in errs}]
        have = [have[i] for i in keep]
        arr = arr[keep]
        print(f"  encoding failed for {len(errs)} runs (dropped)")
    arr = arr[:len(have)]
    np.save(cache, arr)
    (out_dir / f"{tag}_runs.txt").write_text("\n".join(have) + "\n")
    print(f"  {cache.name} {arr.shape} in {time.time()-t0:.1f}s")
    return arr


def index_vcf_dir(vcf_dir: Path, suffix: str) -> dict:
    if not vcf_dir.is_dir():
        raise FileNotFoundError(f"VCF directory not found: {vcf_dir}")
    return {e.name[:-len(suffix)]: vcf_dir / e.name for e in os.scandir(vcf_dir) if e.name.endswith(suffix)}


def main() -> None:
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--vcf_dir", required=True, help="Directory holding one VCF per run, named <run><suffix>.")
    ap.add_argument("--vcf_suffix", default=".vcf")
    args = ap.parse_args()
    spec = load_locus_spec(MDCNN_DIR / "mdcnn_locus_columns.npz")
    print(f"template: {spec.n_loci} loci x {spec.n_cols} columns; total width {int(spec.width.sum())}")
    print(f"admission rule: FRS >= {PAPER_MIN_FRS}, DP >= {PAPER_MIN_DP}")

    train_runs, per_drug = load_train_runs()
    ext_runs = [r for r in EXT_LIST.read_text().split() if r]
    print(f"development union {len(train_runs):,} (18 drugs); PRJEB2138 {len(ext_runs):,}")

    print("indexing VCFs ...")
    vcf_index = index_vcf_dir(Path(args.vcf_dir), args.vcf_suffix)

    tr_missing = [r for r in train_runs if r not in vcf_index]
    ex_missing = [r for r in ext_runs if r not in vcf_index]
    print(f"missing VCF: development {len(tr_missing)}, external {len(ex_missing)}")

    print("\n[development]")
    encode([r for r in train_runs if r in vcf_index], vcf_index, spec, "train")
    print("\n[external PRJEB2138]")
    encode(ext_runs, vcf_index, spec, "external_2138")

    summary = {
        "admission": {"min_frs": PAPER_MIN_FRS, "min_dp": PAPER_MIN_DP,
                      "gt_requires_alt": True,
                      "source": "Green et al. 2022 Nat Commun"},
        "train": {"n_union": len(train_runs),
                  "n_with_vcf": len(train_runs) - len(tr_missing),
                  "per_drug_sizes": {k: len(v) for k, v in sorted(per_drug.items())},
                  "source_json": str(SPLIT_DIR / "*_final_fulltrain_all.json")},
        "external_2138": {"n": len(ext_runs), "n_with_vcf": len(ext_runs) - len(ex_missing)},
        "overlap": {"train∩external_2138": len(set(train_runs) & set(ext_runs))},
        "labels": {"train": str(DEV_CSV),
                   "external": str(PKG / "data" / "final_result_external_PRJEB2138.csv")},
    }
    mem = {k: [r for r in v if r in vcf_index] for k, v in per_drug.items()}
    (CODES_DIR / "drug_membership.json").write_text(
        json.dumps(mem, ensure_ascii=False))
    (CODES_DIR / "runs_summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2))
    print(f"\noverlap check: {summary['overlap']}")
    print(f"✓ {HERE/'codes'/'runs_summary.json'}")


if __name__ == "__main__":
    main()

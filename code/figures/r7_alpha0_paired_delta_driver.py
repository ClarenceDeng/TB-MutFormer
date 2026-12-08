#!/usr/bin/env python3
"""Recompute the headline paired-bootstrap AUROC deltas (TB-MutFormer vs
MD-CNN / TB-Profiler / WHO v2) using the alpha=0 external predictions, so the
final-model (alpha=0) head-to-head is self-consistent.

Reuses reviewer_paired_delta_auroc.py verbatim (same seed 42, 10000 iters, same
paired bootstrap); only swaps TBGF_DIR to the alpha=0 external eval dir and OUT
to article/supplementary/_source_data. Baselines are alpha-independent.
"""
import os
import importlib.util
from pathlib import Path

PKG_ROOT = Path(__file__).resolve().parents[2]
spec = importlib.util.spec_from_file_location(
    "rpda", str(Path(__file__).resolve().parent / "reviewer_paired_delta_auroc.py"))
rpda = importlib.util.module_from_spec(spec)
spec.loader.exec_module(rpda)

# Override paths to the alpha=0 final model.
rpda.TBGF_DIR = str(PKG_ROOT / "results" / "external_eval_PRJEB2138" / "fullaf")
if not os.path.isdir(rpda.TBGF_DIR):
    raise FileNotFoundError(f"expected alpha=0 external predictions at {rpda.TBGF_DIR}")
rpda.OUT = str(PKG_ROOT / "results" / "supplementary" / "_source_data")
os.makedirs(rpda.OUT, exist_ok=True)

if __name__ == "__main__":
    rpda.main()

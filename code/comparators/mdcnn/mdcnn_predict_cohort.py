#!/usr/bin/env python3
"""Shared MD-CNN encoding helpers: per-run VCF encoding with the published admission rule (ALT in GT, FRS >= 0.75, DP >= 20) and compact-code to one-hot conversion.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import subprocess
import sys
import time
from multiprocessing import Pool
from pathlib import Path

import importlib.util as _ilu
if _ilu.find_spec("tf_keras") is not None:
    os.environ.setdefault("TF_USE_LEGACY_KERAS", "1")

import numpy as np
import pandas as pd

MDCNN_DIR = Path(__file__).resolve().parent
PKG = Path(__file__).resolve().parents[3]
if str(MDCNN_DIR) not in sys.path:
    sys.path.insert(0, str(MDCNN_DIR))
from mdcnn_encode import (  # noqa: E402
    BASE_TO_COLUMN, encode_locus_strings, load_locus_spec, load_reference,
    parse_vcf, variants_to_base_map,
)
from mdcnn_predict import TARGET_DRUGS, load_model  # noqa: E402

DRUG_SHORT = {d: s for d, s in zip(
    TARGET_DRUGS, ["RIF", "INH", "PZA", "EMB", "SM", "LFX", "CPM", "AMK",
                   "MFX", "OFX", "KAN", "ETO", "CIP"])}

REF_FASTA = str(PKG / "data" / "reference" / "sequence.fasta")

_G: dict = {}

# Methods "Analysis of mis-predicted isolates"：
#   * "at least **75% support for a non-reference allele**"；
#     "Sites falling between 25% and 75% support for non-reference alleles are
#      labeled as uncertain and do not contribute"  → FRS ≥ 0.75
#   * "number of high quality reads ≥ 20"              → DP ≥ 20
PAPER_MIN_FRS = 0.75
PAPER_MIN_DP = 20


def _worker_init(ref_path: str, spec_path: str) -> None:
    _G["ref"] = load_reference(ref_path)
    _G["spec"] = load_locus_spec(spec_path)


def _worker_encode(task):
    run, vcf_path, min_qual = task
    spec = _G["spec"]
    try:
        bm, _st = variants_to_base_map(parse_vcf(vcf_path), _G["ref"],
                                       min_qual=min_qual, require_pass=False,
                                       min_frs=PAPER_MIN_FRS, min_dp=PAPER_MIN_DP)
        strings = encode_locus_strings(_G["ref"], bm, spec)
    except Exception as exc:  # noqa: BLE001
        return run, None, f"{type(exc).__name__}: {exc}"
    total = int(spec.width.sum())
    codes = np.empty(total, dtype=np.uint8)
    off = 0
    for l, w in enumerate(spec.width):
        w = int(w)
        for j, ch in enumerate(strings[l]):
            codes[off + j] = BASE_TO_COLUMN[ch]
        off += w
    return run, codes, None


def codes_to_X(codes: np.ndarray, spec) -> np.ndarray:
    n, n_cols, n_loci = codes.shape[0], spec.n_cols, spec.n_loci
    X = np.zeros((n, 5, n_cols, n_loci), dtype=np.float32)
    rows = np.arange(n)[:, None]
    off = 0
    for l, w in enumerate(spec.width):
        w = int(w)
        blk = codes[:, off:off + w]                       # (n, w)
        X[rows, blk, np.arange(w)[None, :], l] = 1.0
        off += w
    return X


PAD_CODE = 5


class GpuSampler:

    def __init__(self, gpu_index: int = 0, interval: float = 0.5):
        self.gpu = gpu_index
        self.interval = interval
        self.peak_mib = 0
        self._stop = False
        self._t = None

    def _run(self) -> None:
        while not self._stop:
            try:
                out = subprocess.run(
                    ["nvidia-smi", "--query-gpu=memory.used",
                     "--format=csv,noheader,nounits", "-i", str(self.gpu)],
                    capture_output=True, text=True, timeout=2.0).stdout.strip()
                if out:
                    self.peak_mib = max(self.peak_mib, int(out.splitlines()[0]))
            except Exception:  # noqa: BLE001
                pass
            time.sleep(self.interval)

    def start(self) -> None:
        import threading
        self._t = threading.Thread(target=self._run, daemon=True)
        self._t.start()

    def stop(self) -> None:
        self._stop = True
        if self._t:
            self._t.join(timeout=2.0)


def codes_to_Y(codes: np.ndarray, spec) -> np.ndarray:
    n = codes.shape[0]
    Y = np.full((n, spec.n_cols, spec.n_loci), PAD_CODE, dtype=np.uint8)
    off = 0
    for l, w in enumerate(spec.width):
        w = int(w)
        Y[:, :w, l] = codes[:, off:off + w]
        off += w
    return Y


def Y_to_X_device(Y, model, tf, use_gpu: bool):
    dev = "/GPU:0" if use_gpu else "/CPU:0"
    with tf.device(dev):
        x = tf.cast(tf.convert_to_tensor(np.asarray(Y)), tf.int32)
        oh = tf.one_hot(x, PAD_CODE + 1)[..., :5]
        Xt = tf.transpose(oh, [0, 3, 1, 2])            # (N, 5, n_cols, 18)
        out = model(Xt, training=False)
    return out.numpy()







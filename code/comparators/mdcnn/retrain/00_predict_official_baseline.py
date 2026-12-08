#!/usr/bin/env python
"""Apply the published MD-CNN weights zero-shot to the PRJEB2138 external cohort.
"""
from __future__ import annotations

import importlib.util as _ilu
import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd

PKG = Path(__file__).resolve().parents[4]
MDCNN_DIR = Path(__file__).resolve().parents[1]
CODES_DIR = PKG / "data" / "mdcnn_codes"
OUT_DIR = PKG / "results" / "baseline" / "mdcnn_retrained"
CV_DIR = PKG / "results" / "baseline" / "mdcnn_retrained_cv"
sys.path.insert(0, str(MDCNN_DIR))

if _ilu.find_spec("tf_keras") is not None:
    os.environ.setdefault("TF_USE_LEGACY_KERAS", "1")

import tensorflow as tf                                          # noqa: E402
from mdcnn_encode import load_locus_spec                         # noqa: E402
from mdcnn_predict import load_model                             # noqa: E402
from mdcnn_predict_cohort import codes_to_Y, Y_to_X_device       # noqa: E402


def main() -> None:
    for g in tf.config.list_physical_devices("GPU"):
        try:
            tf.config.experimental.set_memory_growth(g, True)
        except Exception:  # noqa: BLE001
            pass
    spec = load_locus_spec(MDCNN_DIR / "mdcnn_locus_columns.npz")
    codes = np.load(CODES_DIR / "external_2138_codes.npy")
    runs = (CODES_DIR / "external_2138_runs.txt").read_text().split()
    assert codes.shape[0] == len(runs)

    model = load_model(PKG / "models" / "mdcnn" / "published" / "MDCNN_saved_model")
    preds = []
    for s in range(0, codes.shape[0], 256):
        Y = codes_to_Y(codes[s:s + 256], spec)
        preds.append(Y_to_X_device(Y, model, tf, True))
    P = np.concatenate(preds, axis=0)

    from mdcnn_predict import TARGET_DRUGS
    df = pd.DataFrame(1.0 - P, columns=TARGET_DRUGS)
    df.insert(0, "Run", runs)
    out = OUT_DIR / "pred_mdcnn_official_external_2138.csv"
    out.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(out, index=False)
    print(f"✓ {out}  n={len(runs)}")


if __name__ == "__main__":
    main()

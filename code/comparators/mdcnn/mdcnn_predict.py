#!/usr/bin/env python3
"""Load the published MD-CNN SavedModel with its custom loss and metric objects.
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from mdcnn_encode import (  # noqa: E402
    build_X, encode_locus_strings, load_locus_spec, load_reference,
    locus_string_to_fasta, parse_vcf, variants_to_base_map,
)


TARGET_DRUGS = [
    "RIFAMPICIN", "ISONIAZID", "PYRAZINAMIDE", "ETHAMBUTOL", "STREPTOMYCIN",
    "LEVOFLOXACIN", "CAPREOMYCIN", "AMIKACIN", "MOXIFLOXACIN", "OFLOXACIN",
    "KANAMYCIN", "ETHIONAMIDE", "CIPROFLOXACIN",
]


def _custom_objects():
    import tensorflow as tf

    def masked_multi_weighted_bce(y_true, y_pred):
        eps = tf.keras.backend.epsilon()
        y_pred = tf.clip_by_value(y_pred, eps, 1.0 - eps)
        y_true_ = tf.cast(tf.greater(y_true, 0.0), tf.float32)
        mask = tf.cast(tf.not_equal(y_true, 0.0), tf.float32)
        num_not_missing = tf.reduce_sum(mask, axis=-1)
        alpha = tf.abs(y_true)
        bce = (-alpha * y_true_ * tf.math.log(y_pred)
               - (1.0 - alpha) * (1.0 - y_true_) * tf.math.log(1.0 - y_pred))
        return tf.reduce_sum(bce * mask, axis=-1) / num_not_missing

    def masked_weighted_accuracy(y_true, y_pred):
        total = tf.reduce_sum(tf.cast(tf.not_equal(y_true, 0.0), tf.float32))
        y_true_ = tf.cast(tf.greater(y_true, 0.0), tf.float32)
        mask = tf.cast(tf.not_equal(y_true, 0.0), tf.float32)
        correct = tf.reduce_sum(tf.cast(tf.equal(y_true_, tf.round(y_pred)), tf.float32) * mask)
        return correct / total

    return {"masked_multi_weighted_bce": masked_multi_weighted_bce,
            "masked_weighted_accuracy": masked_weighted_accuracy}


def load_model(model_dir: Path):
    import tensorflow as tf
    for g in tf.config.list_physical_devices("GPU"):
        try:
            tf.config.experimental.set_memory_growth(g, True)
        except Exception:  # noqa: BLE001
            pass
    return tf.keras.models.load_model(str(model_dir),
                                      custom_objects=_custom_objects(),
                                      compile=False)







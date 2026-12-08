#!/usr/bin/env python
"""Retrain MD-CNN from scratch on the TB-MutFormer development cohort and predict PRJEB2138.

Architecture, masked multi-weighted BCE loss, alpha matrix, Adam(lr=exp(-9)) and batch size 128
follow the published MD-CNN code. Training uses a 10% internal validation split for at most
250 epochs with early stopping on validation loss (patience 20).
"""
from __future__ import annotations

import argparse
import importlib.util as _ilu
import json
import os
import time
from pathlib import Path

import numpy as np
import pandas as pd

if _ilu.find_spec("tf_keras") is not None:
    os.environ.setdefault("TF_USE_LEGACY_KERAS", "1")

import tensorflow as tf                                             # noqa: E402
from tensorflow.keras import layers, models                         # noqa: E402
from tensorflow.keras.optimizers import Adam                        # noqa: E402

PKG = Path(__file__).resolve().parents[4]
MDCNN_DIR = Path(__file__).resolve().parents[1]
CODES_DIR = PKG / "data" / "mdcnn_codes"
OUT_DIR = PKG / "results" / "baseline" / "mdcnn_retrained"
CV_DIR = PKG / "results" / "baseline" / "mdcnn_retrained_cv"

LABEL_CSV = str(PKG / "data" / "final_result.csv")
EXT_LABEL_CSV = str(PKG / "data" / "final_result_external_PRJEB2138.csv")
MEMBERSHIP = CODES_DIR / "drug_membership.json"
EXTERNAL_SPLIT = "external_2138"

TARGET_DRUGS = [
    "RIFAMPICIN", "ISONIAZID", "PYRAZINAMIDE", "ETHAMBUTOL", "STREPTOMYCIN",
    "LEVOFLOXACIN", "CAPREOMYCIN", "AMIKACIN", "MOXIFLOXACIN", "OFLOXACIN",
    "KANAMYCIN", "ETHIONAMIDE", "CIPROFLOXACIN",
]
DRUG_SHORT = ["RIF", "INH", "PZA", "EMB", "SM", "LFX", "CPM", "AMK",
              "MFX", "OFX", "KAN", "ETO", "CIP"]
PAD_CODE = 5


# --------------------------------------------------------------------------- #
# --------------------------------------------------------------------------- #
def masked_multi_weighted_bce(alpha, y_pred):
    eps = 1e-7
    y_pred = tf.clip_by_value(y_pred, eps, 1.0 - eps)
    y_true_ = tf.cast(tf.greater(alpha, 0.0), tf.float32)
    mask = tf.cast(tf.not_equal(alpha, 0.0), tf.float32)
    num_not_missing = tf.maximum(tf.reduce_sum(mask, axis=-1), 1.0)
    a = tf.abs(alpha)
    bce = (-a * y_true_ * tf.math.log(y_pred)
           - (1.0 - a) * (1.0 - y_true_) * tf.math.log(1.0 - y_pred))
    return tf.reduce_sum(bce * mask, axis=-1) / num_not_missing


def masked_weighted_accuracy(alpha, y_pred):
    y_true_ = tf.cast(tf.greater(alpha, 0.0), tf.float32)
    mask = tf.cast(tf.not_equal(alpha, 0.0), tf.float32)
    total = tf.reduce_sum(mask)
    correct = tf.reduce_sum(tf.cast(tf.equal(y_true_, tf.round(y_pred)), tf.float32) * mask)
    return correct / total


def get_conv_nn(l_longest: int, n_loci: int, filter_size: int = 12):
    model = models.Sequential()
    model.add(layers.Conv2D(64, (5, filter_size), data_format="channels_last",
                            activation="relu", input_shape=(5, l_longest, n_loci)))
    model.add(layers.Lambda(lambda x: tf.squeeze(x, axis=1)))
    model.add(layers.Conv1D(64, 12, activation="relu"))
    model.add(layers.MaxPooling1D(3))
    model.add(layers.Conv1D(32, 3, activation="relu"))
    model.add(layers.Conv1D(32, 3, activation="relu"))
    model.add(layers.MaxPooling1D(3))
    model.add(layers.Flatten())
    model.add(layers.Dense(256, activation="relu", name="d1"))
    model.add(layers.Dense(256, activation="relu", name="d2"))
    model.add(layers.Dense(len(TARGET_DRUGS), activation="sigmoid", name="d4"))
    model.compile(optimizer=Adam(learning_rate=float(np.exp(-9.0))),
                  loss=masked_multi_weighted_bce,
                  metrics=[masked_weighted_accuracy])
    return model


def alpha_matrix(y: np.ndarray, ref_idx: np.ndarray | None = None) -> np.ndarray:
    out = np.zeros_like(y, dtype=np.float32)
    ref = y if ref_idx is None else y[ref_idx]
    for d in range(y.shape[1]):
        col_ref = ref[:, d]
        n_r = int((col_ref == 0).sum())
        n_s = int((col_ref == 1).sum())
        if n_r + n_s == 0:
            continue
        a = n_r / float(n_r + n_s)
        col = y[:, d]
        out[col == 1, d] = a
        out[col == 0, d] = -a
    return out


# --------------------------------------------------------------------------- #
def load_codes(split: str):
    arr = np.load(CODES_DIR / f"{split}_codes.npy")
    runs = (CODES_DIR / f"{split}_runs.txt").read_text().split()
    assert arr.shape[0] == len(runs), (arr.shape, len(runs))
    return arr, runs


def load_labels(runs: list[str]) -> np.ndarray:
    lab = pd.read_csv(LABEL_CSV, low_memory=False)
    lab.columns = [c.strip().lstrip("\ufeff") for c in lab.columns]
    lab = lab.set_index("Run")
    sub = lab.reindex(runs)
    y = np.full((len(runs), len(TARGET_DRUGS)), -1, dtype=np.int8)
    for k, s in enumerate(DRUG_SHORT):
        if s not in sub.columns:
            continue
        col = sub[s].astype(str).str.upper()
        y[col == "R", k] = 0
        y[col == "S", k] = 1
    if MEMBERSHIP.exists():
        mem = json.loads(MEMBERSHIP.read_text())
        idx = {r: i for i, r in enumerate(runs)}
        for k, s in enumerate(DRUG_SHORT):
            allowed = set(mem.get(s, []))
            if not allowed:
                y[:, k] = -1
                continue
            keep = np.fromiter((r in allowed for r in runs), dtype=bool, count=len(runs))
            y[~keep, k] = -1
    return y


def build_pad_map(spec) -> np.ndarray:
    n_cols, n_loci = spec.n_cols, spec.n_loci
    pos = np.full(n_loci * n_cols, -1, dtype=np.int32)
    off = 0
    for l, w in enumerate(spec.width):
        w = int(w)
        cols = np.arange(w, dtype=np.int32)
        pos[l * n_cols + cols] = off + cols
        off += w
    return pos


class OneHot:

    def __init__(self, spec, device: str):
        self.n_cols, self.n_loci = spec.n_cols, spec.n_loci
        self.device = device
        pos = build_pad_map(spec)
        self.valid = tf.constant(pos >= 0)
        self.idx = tf.constant(np.clip(pos, 0, int(spec.width.sum()) - 1))

    def __call__(self, codes_b):
        with tf.device(self.device):
            flat = tf.reshape(codes_b, (tf.shape(codes_b)[0], -1))
            gathered = tf.gather(flat, self.idx, axis=1)
            gathered = tf.where(self.valid[None, :], gathered,
                                tf.cast(PAD_CODE, gathered.dtype))
            Y = tf.reshape(gathered, (-1, self.n_loci, self.n_cols))
            oh = tf.one_hot(tf.cast(Y, tf.int32), PAD_CODE + 1)[..., :5]
            # (B, n_loci, n_cols, 5) → (B, 5, n_cols, n_loci)
            return tf.transpose(oh, [0, 3, 2, 1])


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--epochs", type=int, default=250)
    ap.add_argument("--patience", type=int, default=20,
                    help="early-stopping patience on val_loss (0 disables)")
    ap.add_argument("--batch", type=int, default=128)
    ap.add_argument("--val-frac", type=float, default=0.10)
    ap.add_argument("--filter-size", type=int, default=12)
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--gpu", default="0")
    ap.add_argument("--out-dir", default=str(OUT_DIR))
    ap.add_argument("--smoke", type=int, default=0, help="if >0, use only the first N samples (smoke test)")
    a = ap.parse_args()

    os.environ.setdefault("CUDA_VISIBLE_DEVICES", a.gpu)
    out_dir = Path(a.out_dir); out_dir.mkdir(parents=True, exist_ok=True)
    np.random.seed(a.seed); tf.random.set_seed(a.seed)

    for g in tf.config.list_physical_devices("GPU"):
        try:
            tf.config.experimental.set_memory_growth(g, True)
        except Exception:  # noqa: BLE001
            pass
    dev = "/GPU:0" if tf.config.list_physical_devices("GPU") else "/CPU:0"
    print(f"device {dev}")

    codes, runs = load_codes("train")
    y = load_labels(runs)
    print(f"training set {len(runs):,} samples; samples with a phenotype "
          f"{int((y != -1).any(axis=1).sum()):,}")
    keep = np.where((y != -1).any(axis=1))[0]
    codes, runs, y = codes[keep], [runs[i] for i in keep], y[keep]
    if a.smoke:
        codes, runs, y = codes[:a.smoke], runs[:a.smoke], y[:a.smoke]
    print(f"training on {len(runs):,} samples")

    n = len(runs)
    rng = np.random.RandomState(a.seed)
    perm = rng.permutation(n)
    n_val = int(round(n * a.val_frac))
    va, tr = perm[:n_val], perm[n_val:]
    alpha = alpha_matrix(y, ref_idx=tr)
    print(f"train {len(tr):,} / val {len(va):,}；"
          f"mean |alpha| {np.abs(alpha[tr]).mean():.4f}")

    codes_t = tf.constant(codes)
    alpha_t = tf.constant(alpha, dtype=tf.float32)

    oh = OneHot(_spec(), dev)

    def make_ds(idx, shuffle: bool):
        ds = tf.data.Dataset.from_tensor_slices((tf.gather(codes_t, idx),
                                                 tf.gather(alpha_t, idx)))
        if shuffle:
            ds = ds.shuffle(min(len(idx), 8192), seed=a.seed, reshuffle_each_iteration=True)
        ds = ds.batch(a.batch, drop_remainder=False)
        ds = ds.map(lambda c, al: (oh(c), al), num_parallel_calls=tf.data.AUTOTUNE)
        return ds.prefetch(tf.data.AUTOTUNE)

    ds_tr = make_ds(tr, True)
    ds_va = make_ds(va, False)
    X_sample = oh(codes_t[:2])
    print(f"input tensor {X_sample.shape}")

    model = get_conv_nn(int(X_sample.shape[2]), int(X_sample.shape[3]), a.filter_size)
    model.summary(print_fn=lambda s: print("   " + s))

    ckpt = out_dir / "mdcnn_retrained.weights.h5"
    cbs = [tf.keras.callbacks.ModelCheckpoint(
               filepath=str(ckpt), monitor="val_loss", save_best_only=True,
               save_weights_only=True, verbose=1),
           tf.keras.callbacks.CSVLogger(str(out_dir / "history.csv"))]
    if a.patience > 0:
        cbs.append(tf.keras.callbacks.EarlyStopping(
            monitor="val_loss", patience=a.patience, restore_best_weights=True,
            verbose=1))
    t0 = time.time()
    hist = model.fit(ds_tr, validation_data=ds_va, epochs=a.epochs,
                     callbacks=cbs, verbose=2)
    train_s = time.time() - t0
    print(f"training finished in {train_s:.1f}s (max {a.epochs} epochs)")

    model.load_weights(str(ckpt))
    metas = {}
    for split in (EXTERNAL_SPLIT,):
        c, rr = load_codes(split)
        t1 = time.time()
        preds = []
        for s in range(0, c.shape[0], 512):
            xb = oh(tf.constant(c[s:s + 512]))
            preds.append(model(xb, training=False).numpy())
        P = np.concatenate(preds, axis=0)
        t_f = time.time() - t1
        df = pd.DataFrame(1.0 - P, columns=TARGET_DRUGS)
        df.insert(0, "Run", rr)
        df.to_csv(out_dir / f"pred_mdcnnA_{split}.csv", index=False)
        metas[split] = {"n": int(c.shape[0]), "forward_seconds": round(t_f, 3),
                        "samples_per_sec_forward": round(c.shape[0] / max(t_f, 1e-9), 1)}
        print(f"  → pred_mdcnnA_{split}.csv  n={c.shape[0]:,}  forward={t_f:.2f}s")

    meta = {"scheme": "MD-CNN retrained from scratch on the TB-MutFormer fulltrain_all splits",
            "admission": {"min_frs": 0.75, "min_dp": 20,
                          "note": "Green et al. 2022 Nat Commun"},
            "train_cohort": {"source": "data/splits/*_final_fulltrain_all.json (union over 18 drugs)",
                             "n_union": "see data/mdcnn_codes/runs_summary.json",
                             "note": "the 841 PRJEB2138 runs are excluded; labels are masked per drug by training membership"},
            "official_final_params": {"filter_size": a.filter_size, "N_epochs": 250,
                                      "batch_size": 128, "lr": float(np.exp(-9.0))},
            "run": {"epochs": a.epochs, "batch": a.batch, "val_frac": a.val_frac,
                    "seed": a.seed, "n_train": int(len(tr)), "n_val": int(len(va)),
                    "train_seconds": round(train_s, 1),
                    "epochs_run": len(hist.history["loss"]),
                    "patience": a.patience,
                    "best_val_loss": float(np.min(hist.history["val_loss"])),
                    "best_epoch": int(np.argmin(hist.history["val_loss"]) + 1)},
            "not_used": "the published MD-CNN training data (set1_original_10202) were not used",
            "pred": metas}
    (out_dir / "train_meta.json").write_text(json.dumps(meta, ensure_ascii=False, indent=2))
    print(f"\n✓ {out_dir/'train_meta.json'}")


def _spec():
    import sys
    sys.path.insert(0, str(MDCNN_DIR))
    from mdcnn_encode import load_locus_spec
    return load_locus_spec(MDCNN_DIR / "mdcnn_locus_columns.npz")


if __name__ == "__main__":
    main()

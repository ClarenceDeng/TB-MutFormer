#!/usr/bin/env python3
"""Train one MD-CNN per drug and fold on the TB-MutFormer five-fold splits.
"""
from __future__ import annotations

import argparse
import importlib.util
import json
import os
import time
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
_spec = importlib.util.spec_from_file_location(
    "mdcnn_train", HERE / "02_train_mdcnn_retrained.py")
M = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(M)

PKG = Path(__file__).resolve().parents[4]
SPLIT_DIR = PKG / "data" / "splits"
LABEL_CSV = TBGF / "data/final_result.csv"
DRUGS = ["AMK", "CPM", "EMB", "INH", "LFX", "MFX", "OFX", "PZA", "RIF", "SM"]


def drug_labels(runs: list[str], drug: str) -> np.ndarray:
    lab = pd.read_csv(LABEL_CSV, low_memory=False)
    lab.columns = [c.strip().lstrip("\ufeff") for c in lab.columns]
    lab = lab.set_index("Run").reindex(runs)
    col = lab[drug].astype(str).str.upper()
    out = np.full(len(runs), -1, dtype=np.int8)
    out[(col == "R").to_numpy()] = 0
    out[(col == "S").to_numpy()] = 1
    return out


def auroc(y_true: np.ndarray, score: np.ndarray) -> float:
    y_true = np.asarray(y_true).astype(int)
    score = np.asarray(score, dtype=float)
    pos, neg = (y_true == 1), (y_true == 0)
    n_pos, n_neg = int(pos.sum()), int(neg.sum())
    if n_pos == 0 or n_neg == 0:
        return float("nan")
    order = np.argsort(score, kind="mergesort")
    ranks = np.empty(len(score), dtype=float)
    ranks[order] = np.arange(1, len(score) + 1)
    s_sorted = score[order]
    i = 0
    while i < len(s_sorted):
        j = i
        while j + 1 < len(s_sorted) and s_sorted[j + 1] == s_sorted[i]:
            j += 1
        if j > i:
            ranks[order[i:j + 1]] = (i + 1 + j + 1) / 2.0
        i = j + 1
    return float((ranks[pos].sum() - n_pos * (n_pos + 1) / 2.0) / (n_pos * n_neg))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--drug", required=True, choices=DRUGS)
    ap.add_argument("--fold", type=int, required=True, choices=[1, 2, 3, 4, 5])
    ap.add_argument("--epochs", type=int, default=120)
    ap.add_argument("--patience", type=int, default=15)
    ap.add_argument("--batch", type=int, default=64)
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--gpu", default="0")
    ap.add_argument("--out-dir", default=str(PKG / "results" / "baseline" / "mdcnn_retrained_cv"))
    a = ap.parse_args()

    os.environ.setdefault("CUDA_VISIBLE_DEVICES", a.gpu)
    import tensorflow as tf
    for g in tf.config.list_physical_devices("GPU"):
        try:
            tf.config.experimental.set_memory_growth(g, True)
        except Exception:  # noqa: BLE001
            pass
    dev = "/GPU:0" if tf.config.list_physical_devices("GPU") else "/CPU:0"
    np.random.seed(a.seed)
    tf.random.set_seed(a.seed)

    out_dir = Path(a.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    tag = f"{a.drug}_fold{a.fold}"
    done = out_dir / f"{tag}.json"
    if done.exists():
        print(f"[skip] {tag} already done")
        return

    codes, runs = M.load_codes("train")
    idx = {r: i for i, r in enumerate(runs)}
    j = json.loads((SPLIT_DIR / f"{a.drug}_final_fold{a.fold}of5.json").read_text())
    lab = drug_labels(runs, a.drug)

    tr = np.array([idx[r] for r in j["train"] if r in idx and lab[idx[r]] >= 0])
    va = np.array([idx[r] for r in j["val"] if r in idx and lab[idx[r]] >= 0])
    print(f"{tag}: train {len(tr):,} / val {len(va):,} (with S/R phenotype)")

    y = np.full((len(runs), len(M.TARGET_DRUGS)), -1, dtype=np.int8)
    y[:, M.DRUG_SHORT.index(a.drug)] = lab
    alpha = M.alpha_matrix(y, ref_idx=tr)
    alpha_t = tf.constant(alpha, dtype=tf.float32)
    codes_t = tf.constant(codes)

    oh = M.OneHot(M._spec(), dev)
    X_sample = oh(codes_t[:2])
    model = M.get_conv_nn(int(X_sample.shape[2]), int(X_sample.shape[3]), 12)
    model.compile(optimizer=M.Adam(learning_rate=float(np.exp(-9.0))),
                  loss=M.masked_multi_weighted_bce,
                  metrics=[M.masked_weighted_accuracy])

    rng = np.random.RandomState(1000 + a.fold)
    perm = rng.permutation(len(tr))
    n_val = max(1, int(round(len(tr) * 0.10)))
    v_fit, t_fit = tr[perm[:n_val]], tr[perm[n_val:]]

    def ds(ids, shuffle):
        d = tf.data.Dataset.from_tensor_slices(
            (tf.gather(codes_t, ids), tf.gather(alpha_t, ids)))
        if shuffle:
            d = d.shuffle(min(len(ids), 8192), seed=a.seed,
                          reshuffle_each_iteration=True)
        d = d.batch(a.batch).map(lambda c, al: (oh(c), al),
                                 num_parallel_calls=tf.data.AUTOTUNE)
        return d.prefetch(tf.data.AUTOTUNE)

    ckpt = out_dir / f"{tag}.weights.h5"
    cbs = [tf.keras.callbacks.ModelCheckpoint(
               str(ckpt), monitor="val_loss", save_best_only=True,
               save_weights_only=True, verbose=0),
           tf.keras.callbacks.EarlyStopping(
               monitor="val_loss", patience=a.patience,
               restore_best_weights=True, verbose=0),
           tf.keras.callbacks.CSVLogger(str(out_dir / f"{tag}.history.csv"))]
    t0 = time.time()
    hist = model.fit(ds(t_fit, True), validation_data=ds(v_fit, False),
                     epochs=a.epochs, callbacks=cbs, verbose=2)
    secs = time.time() - t0
    model.load_weights(str(ckpt))

    preds = []
    for s in range(0, len(va), 512):
        xb = oh(tf.constant(codes[va[s:s + 512]]))
        preds.append(model(xb, training=False).numpy())
    P = np.concatenate(preds)[:, M.DRUG_SHORT.index(a.drug)]
    score = 1.0 - P
    truth = (lab[va] == 0).astype(int)                # R=1
    auc = auroc(truth, score)

    rec = {"drug": a.drug, "fold": a.fold,
           "n_train": int(len(t_fit)), "n_val": int(len(va)),
           "n_val_R": int(truth.sum()), "n_val_S": int((1 - truth).sum()),
           "auroc": round(auc, 6),
           "epochs_run": len(hist.history["loss"]),
           "best_epoch": int(np.argmin(hist.history["val_loss"]) + 1),
           "best_val_loss": float(np.min(hist.history["val_loss"])),
           "seconds": round(secs, 1),
           "split_json": str(SPLIT_DIR / f"{a.drug}_final_fold{a.fold}of5.json")}
    done.write_text(json.dumps(rec, ensure_ascii=False, indent=2))
    print(f"[done] {tag}: AUROC={auc:.4f}  n_val={len(va)}  {secs:.0f}s  "
          f"epochs={rec['epochs_run']} (best {rec['best_epoch']})")


if __name__ == "__main__":
    main()

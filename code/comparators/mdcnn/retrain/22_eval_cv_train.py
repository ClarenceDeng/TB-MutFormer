#!/usr/bin/env python3
"""Recompute training-fold AUROC for the five-fold MD-CNN models.
"""
from __future__ import annotations

import argparse
import importlib.util
import json
import os
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
_spec = importlib.util.spec_from_file_location(
    "mdcnn_train", HERE / "02_train_mdcnn_retrained.py")
M = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(M)

from train_cv_common import auroc, drug_labels, SPLIT_DIR, DRUGS  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--drug", required=True, choices=DRUGS)
    ap.add_argument("--fold", type=int, required=True)
    ap.add_argument("--batch", type=int, default=512)
    ap.add_argument("--gpu", default="0")
    ap.add_argument("--out-dir", default=str(Path(__file__).resolve().parents[4] / "results" / "baseline" / "mdcnn_retrained_cv"))
    a = ap.parse_args()

    os.environ.setdefault("CUDA_VISIBLE_DEVICES", a.gpu)
    import tensorflow as tf
    for g in tf.config.list_physical_devices("GPU"):
        try:
            tf.config.experimental.set_memory_growth(g, True)
        except Exception:  # noqa: BLE001
            pass

    out_dir = Path(a.out_dir)
    tag = f"{a.drug}_fold{a.fold}"
    rec_path = out_dir / f"{tag}.json"
    w_path = out_dir / f"{tag}.weights.h5"
    if not rec_path.exists() or not w_path.exists():
        print(f"[skip] {tag} missing json or weights")
        return
    rec = json.loads(rec_path.read_text())
    if "auroc_train" in rec:
        print(f"[skip] {tag} already has auroc_train")
        return

    codes, runs = M.load_codes("train")
    idx = {r: i for i, r in enumerate(runs)}
    j = json.loads((SPLIT_DIR / f"{a.drug}_final_fold{a.fold}of5.json").read_text())
    lab = drug_labels(runs, a.drug)
    tr = np.array([idx[r] for r in j["train"] if r in idx and lab[idx[r]] >= 0])
    va = np.array([idx[r] for r in j["val"] if r in idx and lab[idx[r]] >= 0])

    oh = M.OneHot(M._spec(), "/GPU:0")
    codes_t = tf.constant(codes)
    X_sample = oh(codes_t[:2])
    model = M.get_conv_nn(int(X_sample.shape[2]), int(X_sample.shape[3]), 12)
    model.load_weights(str(w_path))
    k = M.DRUG_SHORT.index(a.drug)

    def predict(ids):
        out = []
        for s in range(0, len(ids), a.batch):
            xb = oh(tf.constant(codes[ids[s:s + a.batch]]))
            out.append(model(xb, training=False).numpy())
        return 1.0 - np.concatenate(out)[:, k]

    s_tr = predict(tr)
    s_va = predict(va)
    auc_tr = auroc((lab[tr] == 0).astype(int), s_tr)
    auc_va = auroc((lab[va] == 0).astype(int), s_va)
    rec["auroc_train"] = round(float(auc_tr), 6)
    rec["auroc_val_recheck"] = round(float(auc_va), 6)
    rec["val_recheck_matches"] = bool(abs(auc_va - rec["auroc"]) < 1e-6)
    rec_path.write_text(json.dumps(rec, ensure_ascii=False, indent=2))
    print(f"[done] {tag}: train AUROC={auc_tr:.4f} | val={auc_va:.4f} "
          f"(recorded {rec['auroc']:.4f}, match={rec['val_recheck_matches']})")


if __name__ == "__main__":
    main()

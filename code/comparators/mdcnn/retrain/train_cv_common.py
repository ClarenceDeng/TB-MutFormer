#!/usr/bin/env python3
"""Helpers shared by the five-fold MD-CNN scripts.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

PKG = Path(__file__).resolve().parents[4]
SPLIT_DIR = PKG / "data" / "splits"
LABEL_CSV = PKG / "data" / "final_result.csv"
DRUGS = ["AMK", "CPM", "EMB", "INH", "LFX", "MFX", "OFX", "PZA", "RIF", "SM"]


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


def drug_labels(runs: list[str], drug: str) -> np.ndarray:
    lab = pd.read_csv(LABEL_CSV, low_memory=False)
    lab.columns = [c.strip().lstrip("\ufeff") for c in lab.columns]
    lab = lab.set_index("Run").reindex(runs)
    col = lab[drug].astype(str).str.upper()
    out = np.full(len(runs), -1, dtype=np.int8)
    out[(col == "R").to_numpy()] = 0
    out[(col == "S").to_numpy()] = 1
    return out

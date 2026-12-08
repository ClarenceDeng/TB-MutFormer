import sys, os as _os
_SCRIPT_DIR = _os.path.dirname(_os.path.abspath(__file__))
if _SCRIPT_DIR not in sys.path:
    sys.path.insert(0, _SCRIPT_DIR)

from config import *

"""Loss functions, binary metrics, evaluation helpers."""
import time, ast, re, math, json, glob, importlib.util
import os
import numpy as np
from typing import List, Dict, Any, Tuple, Optional, Set
from pathlib import Path
import torch
from torch.utils.data import Dataset, DataLoader, Sampler
from datetime import datetime
import pandas as pd
from tqdm import tqdm
from sklearn.model_selection import train_test_split
from sklearn.metrics import (accuracy_score, precision_score, recall_score,
                              f1_score, roc_auc_score, confusion_matrix)
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from torch.optim import AdamW
from transformers import get_linear_schedule_with_warmup
from torch.amp import autocast, GradScaler
import torch.nn.functional as F
import argparse
import copy as _copy


__all__ = [
    '_add_gene_weights_noise',
    '_bootstrap_ci_for_metrics',
    '_build_eval_metrics',
    '_compute_binary_metrics_from_arrays',
    '_compute_train_loss',
    '_count_mutation_stats_from_gene_inputs',
    '_derive_pos_weight_from_binary_labels',
    '_derive_pos_weight_from_class_weights',
    '_select_threshold_max_sen_under_spe',
    'supervised_contrastive_loss',
]

def _compute_binary_metrics_from_arrays(y_true: np.ndarray, y_pred: np.ndarray, y_prob: np.ndarray) -> Dict[str, float]:
    # Binary metrics use S/R samples (label 0/1) only; I (label=2) is excluded.
    binary_mask = np.isin(y_true, [0, 1])
    if not np.any(binary_mask):
        return {'acc': float('nan'), 'pre': float('nan'), 'rec': float('nan'),
                'f1': float('nan'), 'spe': float('nan'), 'npv': float('nan'), 'auroc': float('nan')}
    y_true = y_true[binary_mask]
    y_pred = y_pred[binary_mask]
    y_prob = y_prob[binary_mask]
    
    cm = confusion_matrix(y_true, y_pred, labels=[0, 1])
    tn, fp, fn, tp = cm.ravel()
    specificity = (tn / (tn + fp)) if (tn + fp) > 0 else 0.0
    npv = (tn / (tn + fn)) if (tn + fn) > 0 else 0.0
    auroc = roc_auc_score(y_true, y_prob) if len(set(y_true.tolist())) > 1 else 0.0

    acc = accuracy_score(y_true, y_pred)
    pre = precision_score(y_true, y_pred, zero_division=0)
    rec = recall_score(y_true, y_pred, zero_division=0)
    f1 = f1_score(y_true, y_pred, zero_division=0)

    return {
        'acc': float(acc),
        'pre': float(pre),
        'rec': float(rec),
        'f1': float(f1),
        'spe': float(specificity),
        'npv': float(npv),
        'auroc': float(auroc),
    }

def _select_threshold_max_sen_under_spe(
    y_true: np.ndarray,
    y_prob: np.ndarray,
    min_spe: float = 0.95,
) -> float:
    """Select decision threshold that maximizes sensitivity under specificity constraint.

    If no threshold satisfies min_spe, fallback to the threshold with highest specificity,
    and then highest sensitivity as tie-breaker.
    """
    # Exclude I samples; the threshold is chosen on S/R only.
    binary_mask = np.isin(y_true, [0, 1])
    y_true = np.asarray(y_true[binary_mask], dtype=int)
    y_prob = np.asarray(y_prob[binary_mask], dtype=float)
    if y_true.size == 0 or y_prob.size == 0:
        return 0.5

    finite_mask = np.isfinite(y_prob)
    if not np.any(finite_mask):
        return 0.5
    y_true = y_true[finite_mask]
    y_prob = y_prob[finite_mask]
    if y_true.size == 0:
        return 0.5

    candidate_thresholds = np.unique(np.concatenate([
        y_prob,
        np.array([0.0, 0.5, 1.0], dtype=float),
    ]))
    candidate_thresholds = np.clip(candidate_thresholds, 0.0, 1.0)

    best_feasible = None  # (sen, spe, -thr, thr)
    best_any = None       # (spe, sen, -thr, thr)
    tie_tol = 1e-12

    for thr in candidate_thresholds.tolist():
        y_pred = (y_prob >= thr).astype(int)
        cm = confusion_matrix(y_true, y_pred, labels=[0, 1])
        tn, fp, fn, tp = cm.ravel()
        spe = (tn / (tn + fp)) if (tn + fp) > 0 else float('nan')
        sen = (tp / (tp + fn)) if (tp + fn) > 0 else float('nan')

        if np.isfinite(spe) and np.isfinite(sen):
            any_key = (float(spe), float(sen), -float(thr), float(thr))
            if (best_any is None) or (any_key > best_any):
                best_any = any_key

            if float(spe) >= float(min_spe - tie_tol):
                feasible_key = (float(sen), float(spe), -float(thr), float(thr))
                if (best_feasible is None) or (feasible_key > best_feasible):
                    best_feasible = feasible_key

    if best_feasible is not None:
        return float(best_feasible[3])
    if best_any is not None:
        return float(best_any[3])
    return 0.5

def _bootstrap_ci_for_metrics(
    y_true: np.ndarray,
    y_prob: np.ndarray,
    sample_losses: np.ndarray,
    n_bootstrap: int = 300,
    alpha: float = 0.95,
    seed: int = 42,
) -> Dict[str, Tuple[float, float]]:
    # Exclude I samples; CIs are computed on S/R only.
    binary_mask = np.isin(y_true, [0, 1])
    y_true = y_true[binary_mask]
    y_prob = y_prob[binary_mask]
    if len(sample_losses) == len(binary_mask):
        sample_losses = sample_losses[binary_mask]
    n = len(y_true)
    if n == 0:
        return {}

    rng = np.random.default_rng(seed)
    metric_samples: Dict[str, List[float]] = {
        'loss': [],
        'acc': [],
        'pre': [],
        'rec': [],
        'f1': [],
        'spe': [],
        'npv': [],
        'auroc': [],
    }

    for _ in range(max(1, int(n_bootstrap))):
        idx = rng.integers(0, n, size=n)
        bt_true = y_true[idx]
        bt_prob = y_prob[idx]
        bt_pred = (bt_prob >= 0.5).astype(int)
        bt_loss = float(np.mean(sample_losses[idx])) if len(sample_losses) == n else float('nan')

        metric_samples['loss'].append(bt_loss)
        bt_metrics = _compute_binary_metrics_from_arrays(bt_true, bt_pred, bt_prob)
        for key in ['acc', 'pre', 'rec', 'f1', 'spe', 'npv', 'auroc']:
            metric_samples[key].append(float(bt_metrics[key]))

    low_q = (1.0 - alpha) / 2.0
    high_q = 1.0 - low_q
    ci: Dict[str, Tuple[float, float]] = {}
    for key, values in metric_samples.items():
        arr = np.asarray(values, dtype=float)
        arr = arr[np.isfinite(arr)]
        if arr.size == 0:
            ci[key] = (float('nan'), float('nan'))
            continue
        ci[key] = (float(np.quantile(arr, low_q)), float(np.quantile(arr, high_q)))
    return ci

def _count_mutation_stats_from_gene_inputs(
    gene_input_ids_list: List[List[torch.Tensor]],
    event_token_ids: Set[int],
    device: torch.device,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Count sample-level mutation events and mutated genes from tokenized inputs."""
    event_counts: List[int] = []
    mutated_gene_counts: List[int] = []
    for sample_genes in gene_input_ids_list:
        sample_event_count = 0
        sample_mutated_genes = 0
        for gene_tokens in sample_genes:
            event_count = int(sum((gene_tokens == tid).sum().item() for tid in event_token_ids))
            sample_event_count += event_count
            if event_count > 0:
                sample_mutated_genes += 1
        event_counts.append(sample_event_count)
        mutated_gene_counts.append(sample_mutated_genes)
    return (
        torch.tensor(event_counts, device=device, dtype=torch.long),
        torch.tensor(mutated_gene_counts, device=device, dtype=torch.long),
    )

def _build_eval_metrics(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    y_prob: np.ndarray,
    sample_losses: np.ndarray,
) -> Dict[str, float]:
    metrics_core = _compute_binary_metrics_from_arrays(y_true, y_pred, y_prob)
    mean_loss = float(np.mean(sample_losses)) if sample_losses.size > 0 else float('nan')
    return {
        'loss': mean_loss,
        'accuracy': metrics_core['acc'],
        'precision': metrics_core['pre'],
        'recall': metrics_core['rec'],
        'f1': metrics_core['f1'],
        'auc': metrics_core['auroc'],
        # aliases for reporting
        'acc': metrics_core['acc'],
        'pre': metrics_core['pre'],
        'rec': metrics_core['rec'],
        'spe': metrics_core['spe'],
        'npv': metrics_core['npv'],
        'auroc': metrics_core['auroc'],
    }

def supervised_contrastive_loss(
    z: torch.Tensor,
    labels: torch.Tensor,
    temperature: float = 0.07,
    eps: float = 1e-6,
    custom_pos_mask: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    """Supervised Contrastive Loss (SupCon) using label-based or custom positive pairs.

    Within a batch, samples sharing a label form positive pairs and samples with
    different labels form negative pairs. If custom_pos_mask is given, it is
    combined with the label-based positives by union.

    Args:
        z: [B, H] sample embeddings (L2-normalised internally)
        labels: [B] binary labels (0/1)
        temperature: softmax temperature (default 0.07)
        eps: numerical stability constant
        custom_pos_mask: [B, B] optional custom positive mask (e.g. shared mutations), combined with the label mask by union

    Returns:
        scalar SupCon loss
    """
    B = z.size(0)
    if B < 2:
        return torch.tensor(0.0, device=z.device, dtype=z.dtype)

    z = F.normalize(z, dim=-1)  # [B, H]
    sim = torch.matmul(z, z.t()) / temperature  # [B, B]

    # Positives: same label, excluding self.
    labels_bin = (labels > 0.5).long()
    labels_bin = labels_bin.contiguous().view(-1, 1)
    pos_mask = (labels_bin == labels_bin.t()).float()  # [B, B]

    if custom_pos_mask is not None:
        cm = custom_pos_mask.to(device=z.device, dtype=torch.float)
        pos_mask = torch.clamp(pos_mask + cm, max=1.0)

    diag_mask = torch.eye(B, device=z.device, dtype=torch.float)
    pos_mask = pos_mask * (1.0 - diag_mask)

    # Per row, the denominator sums exp(sim) over all other samples (self excluded).
    sim_max = sim.max(dim=1, keepdim=True).values.detach()
    sim_stable = sim - sim_max
    exp_sim = torch.exp(sim_stable)

    exp_sim = exp_sim * (1.0 - diag_mask)

    # Numerator: sum of exp(sim) over positives.
    pos_sum = (exp_sim * pos_mask).sum(dim=1)

    # Denominator: sum of exp(sim) over all samples (positives and negatives).
    denom = exp_sim.sum(dim=1)

    # Rows without any positive (an isolated minority-class sample) are skipped.
    valid = pos_sum > eps
    if not torch.any(valid):
        return torch.tensor(0.0, device=z.device, dtype=z.dtype)

    loss_per_sample = -torch.log(pos_sum[valid] / denom[valid].clamp_min(eps))
    return loss_per_sample.mean()

def _add_gene_weights_noise(
    gene_weights_list: List[List[Optional[torch.Tensor]]],
    noise_std: float = 0.1,
) -> List[List[Optional[torch.Tensor]]]:
    """Apply multiplicative Gaussian noise to gene_weights to diversify contrastive views.

    w' = w * (1 + N(0, noise_std))
    None entries are left unchanged.
    """
    noisy: List[List[Optional[torch.Tensor]]] = []
    for sample_weights in gene_weights_list:
        noisy_sample: List[Optional[torch.Tensor]] = []
        for w in sample_weights:
            if w is not None:
                noise = 1.0 + torch.randn_like(w) * noise_std
                noisy_sample.append(w * noise.clamp_min(0.01))
            else:
                noisy_sample.append(None)
        noisy.append(noisy_sample)
    return noisy

def _compute_train_loss(
    logits: torch.Tensor,
    labels: torch.Tensor,
    class_weights: Optional[torch.Tensor] = None,
    pos_weight_override: Optional[float] = None,
    reduction: str = 'mean',
    focal_gamma: float = 1.0,
) -> torch.Tensor:
    """Compute BCEWithLogits loss, optionally with focal modulation.

    focal_gamma=0: standard BCE
    focal_gamma=1: mild focal — down-weights easy samples without starving gradients
    focal_gamma=2: FL(p_t) = -(1-p_t)^γ log(p_t), aggressive down-weighting
    """
    if logits.ndim == 1:
        binary_logits = logits
    elif logits.shape[-1] == 1:
        binary_logits = logits.squeeze(-1)
    elif logits.shape[-1] >= 2:
        binary_logits = logits[..., 1] - logits[..., 0]
    else:
        raise ValueError(f"Unexpected logits shape for BCE: {tuple(logits.shape)}")

    targets = labels.to(dtype=binary_logits.dtype)
    pos_weight_tensor: Optional[torch.Tensor] = None
    if pos_weight_override is not None and np.isfinite(float(pos_weight_override)) and float(pos_weight_override) > 0.0:
        pos_weight_tensor = torch.tensor(
            float(pos_weight_override), device=binary_logits.device, dtype=binary_logits.dtype,
        )
    elif class_weights is not None and int(class_weights.numel()) >= 2:
        w_neg = float(class_weights[0].detach().item())
        w_pos = float(class_weights[1].detach().item())
        if np.isfinite(w_neg) and np.isfinite(w_pos) and w_neg > 0.0 and w_pos > 0.0:
            pos_weight_tensor = torch.tensor(
                w_pos / w_neg, device=binary_logits.device, dtype=binary_logits.dtype,
            )

    bce = F.binary_cross_entropy_with_logits(
        binary_logits, targets, pos_weight=pos_weight_tensor, reduction='none',
    )

    if focal_gamma > 0.0:
        probs = torch.sigmoid(binary_logits)
        p_t = torch.where(targets > 0.5, probs, 1.0 - probs)
        focal_weight = (1.0 - p_t).pow(focal_gamma)
        bce = focal_weight * bce

    if reduction == 'mean':
        return bce.mean()
    elif reduction == 'sum':
        return bce.sum()
    return bce

def _derive_pos_weight_from_class_weights(class_weights: Optional[torch.Tensor]) -> Optional[float]:
    if class_weights is None or int(class_weights.numel()) < 2:
        return None
    w_neg = float(class_weights[0].detach().item())
    w_pos = float(class_weights[1].detach().item())
    if not (np.isfinite(w_neg) and np.isfinite(w_pos) and w_neg > 0.0 and w_pos > 0.0):
        return None
    return float(w_pos / w_neg)

def _derive_pos_weight_from_binary_labels(labels: torch.Tensor, fallback: Optional[float]) -> Optional[float]:
    if labels is None or int(labels.numel()) <= 0:
        return fallback
    labels_i = labels.detach().to(dtype=torch.long)
    pos = int((labels_i == 1).sum().item())
    neg = int((labels_i == 0).sum().item())
    if pos > 0 and neg > 0:
        return float(neg / pos)
    return fallback

import sys, os as _os
from pathlib import Path
_PACKAGE_ROOT = Path(__file__).resolve().parents[2]
for _code_subdir in (_PACKAGE_ROOT / 'code' / 'tbmutformer', _PACKAGE_ROOT / 'code' / 'analysis'):
    if str(_code_subdir) not in sys.path:
        sys.path.insert(0, str(_code_subdir))

from config import *
from model import *
from data import *
from losses import *
from aa_init import *

# Explicit imports (import * would miss names absent from __all__)
from model import collate_fn, _prepare_batch_to_device
from model import _build_model_config_dict, _save_model_config_json

"""Training loop, evaluation, optimization."""
import os, time, json, math
from typing import List, Dict, Any, Optional
from pathlib import Path
from datetime import datetime
import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader
from torch.optim import AdamW
from transformers import get_linear_schedule_with_warmup
from torch.amp import autocast, GradScaler
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from tqdm import tqdm


def train_model(train_dataset, val_dataset, feature_vocabs,
                learning_rate=2e-5, batch_size=8, epochs=20, patience=10, device=None,
                class_weights=None, model=None, extra_metadata: Optional[Dict[str, Any]] = None,
                num_lineages=0,
                warmup_steps: Optional[int] = None,
                lr_method: str = '',
                output_suffix: str = '',
                num_gene_pool_heads: int = 4,
                contrastive_weight: float = 0.0,
                contrastive_temperature: float = 0.07,
                focal_gamma: float = 1.0,
                experiment_paths: Optional[Dict[str, Path]] = None,
                genes_metadata: Optional[List[Dict[str, Any]]] = None,
                sample_files_metadata: Optional[List[str]] = None,
                all_strains_data_metadata: Optional[List[Dict[str, Any]]] = None,
                num_workers: int = 0,
                grad_accum_steps: int = 1,
                split_data: Optional[Dict[str, List[Dict[str, Any]]]] = None,
                gpu_id: Optional[int] = None,
                return_training_info: bool = False,
                persist_artifacts: bool = True,
                use_flat_sequence_mode: bool = False,
                use_class_balanced_sampler: bool = False,
                target_r_ratio: float = 0.3,
                sampler_seed: int = 42,
                aa_init: str = 'physical',
                esm2_path: Optional[str] = None,
                mic_aux_weight: float = 0.05,
                lineage_aux_weight: float = 0.05,
                disruption_aux_weight: float = 0.05,
                data_loader_config: Optional[Dict[str, Any]] = None,
                suppress_validation_metrics_in_logs: bool = False):
    
    if device is None:
        device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    
    if model is None:
        gene_tag_vocab_size = int(feature_vocabs.get('gene_tag_vocab_size', 256))
        model = GeneSegmentDrugResistanceModel(
            token_vocab_size=feature_vocabs['token_vocab_size'],
            aa_ref_vocab_size=feature_vocabs['aa_ref_vocab_size'],
            aa_alt_vocab_size=feature_vocabs['aa_alt_vocab_size'],
            event_type_vocab_size=feature_vocabs['event_type_vocab_size'],
            nt_signature_vocab_size=feature_vocabs['nt_signature_vocab_size'],
            aa_ref_pad_idx=feature_vocabs['aa_ref_pad_id'],
            aa_alt_pad_idx=feature_vocabs['aa_alt_pad_id'],
            event_type_pad_idx=feature_vocabs['event_type_pad_id'],
            nt_signature_pad_idx=feature_vocabs['nt_signature_pad_id'],
            gene_tag_vocab_size=gene_tag_vocab_size,
            gene_encoder_type='lightweight',
            dropout=0.1,
            num_lineages=num_lineages,
            num_gene_pool_heads=num_gene_pool_heads,
        ).to(device)
    else:
        model.to(device)

    aa_init_strategy = str(aa_init or 'physical').strip().lower()

    # === AA embedding initialisation ===
    if not hasattr(model, '_aa_initialized'):
        model.init_aa_embeddings(
            aa_ref_vocab=feature_vocabs['aa_ref_vocab'],
            aa_alt_vocab=feature_vocabs['aa_alt_vocab'],
            aa_init=aa_init_strategy,
            esm2_path=esm2_path,
        )
        model._aa_initialized = True

    print(f"[Diag] AA init strategy: {aa_init_strategy}")
    print(f"[Diag] Input embedding norms: aa_ref={model.aa_ref_embedding.weight.norm().item():.2f}, "
          f"aa_alt={model.aa_alt_embedding.weight.norm().item():.2f}, "
          f"event_type={model.event_type_embedding.weight.norm().item():.2f}, "
          f"gene_tag={model.gene_tag_embedding.weight.norm().item():.2f}")

    # === Save the model architecture config early so it survives an interrupted run ===
    if persist_artifacts and experiment_paths is not None:
        try:
            config = _build_model_config_dict(
                model, aa_init=aa_init_strategy, esm2_path=esm2_path,
                data_loader_config=data_loader_config,
            )
            _save_model_config_json(config, experiment_paths['root'])
        except Exception as e:
            print(f"[warn] Failed to save model_config.json: {e}")

    disruption_aux_weight = float(disruption_aux_weight)
    lineage_aux_weight = float(lineage_aux_weight)
    mic_aux_weight = float(mic_aux_weight)
    # Optimizer and scheduler
    optimizer = AdamW(model.parameters(), lr=learning_rate, weight_decay=0.001)  # reduced weight decay
    
    use_amp = device.type == 'cuda'
    scaler = GradScaler('cuda', enabled=use_amp)
    
    loader_kwargs = {
        'collate_fn': collate_fn,
        'num_workers': num_workers if num_workers > 0 else None,
        'pin_memory': (device.type == 'cuda'),
        'persistent_workers': (num_workers > 0),
    }
    
    # Training DataLoader (optionally with a class-balanced sampler)
    if use_class_balanced_sampler:
        try:
            batch_sampler = ClassBalancedBatchSampler(
                train_dataset,
                batch_size=batch_size,
                target_r_ratio=target_r_ratio,
                seed=sampler_seed,
            )
            train_loader = DataLoader(train_dataset, batch_sampler=batch_sampler, **loader_kwargs)
        except ValueError as e:
            print(f"[warn] Could not use class-balanced sampler: {e}; falling back to random shuffling")
            train_loader = DataLoader(train_dataset, shuffle=True, batch_size=batch_size, **loader_kwargs)
    else:
        train_loader = DataLoader(train_dataset, shuffle=True, batch_size=batch_size, **loader_kwargs)
    
    val_loader = None
    if val_dataset is not None and len(val_dataset) > 0:
        val_loader = DataLoader(val_dataset, shuffle=False, batch_size=batch_size, **loader_kwargs)
    test_loader = None
    if split_data is not None and split_data.get('test'):
        test_dataset = GeneSegmentDataset(split_data['test'], use_flat_sequence=use_flat_sequence_mode)
        test_loader = DataLoader(test_dataset, shuffle=False, batch_size=batch_size, **loader_kwargs)
    
    method = (lr_method or '').strip().lower()
    total_steps = max(1, len(train_loader) * epochs)
    if warmup_steps is None:
        warmup_steps = total_steps // 10
    warmup_steps = max(0, min(int(warmup_steps), total_steps - 1)) if total_steps > 1 else 0

    # warmup + linear decay
    scheduler = get_linear_schedule_with_warmup(
        optimizer,
        num_warmup_steps=max(0, warmup_steps),
        num_training_steps=total_steps
    )
    scheduler_state = {'step_mode': 'batch'}
    
    best_val_auc = float('-inf')
    best_state_dict: Optional[Dict[str, torch.Tensor]] = None
    train_losses: List[float] = []
    val_losses: List[float] = []
    train_step_losses: List[float] = []
    train_global_steps: List[int] = []
    global_step = 0
    patience_counter = 0
    best_epoch_1based = 0
    train_loop_start_time = time.time()
    if class_weights is not None:
        class_weights = class_weights.to(device)
    global_bce_pos_weight = _derive_pos_weight_from_class_weights(class_weights)
    
    run_label = None
    if extra_metadata:
        run_label = extra_metadata.get('drug')
    gpu_label = 'cpu'
    if gpu_id is not None and int(gpu_id) >= 0:
        gpu_label = str(gpu_id)

    # Precompute augmented-sample weights once; they are constant during training, so avoid rescanning the dataset every step
    n_aug_total = sum(1 for s in train_dataset.strains_data
                      if str(s.get('strain_id', '')).startswith(('AugOnline_', 'AugSample_')))
    n_real_total = len(train_dataset) - n_aug_total
    # Augmented-sample weight: keep a small number of augmented samples from dominating training (conservative defaults)
    # Previous rule: ratio/20 capped at 50, floor 3, which gave excessive weights when augmented samples were very few
    # Current rule: ratio/100 capped at 10, floor 1, which upweights augmented samples smoothly without disturbing the main loss
    aug_weight = max(1.0, min(10.0, n_real_total / max(1, n_aug_total) / 100.0)) if n_aug_total > 0 else 1.0

    for epoch in range(epochs):
        epoch_start_time = time.time()
        model.train()
        model.set_all_trainable()
        epoch_idx_1based = epoch + 1

        print(f"    Epoch {epoch_idx_1based}/{epochs}")
        total_loss = 0
        optimized_step_count = 0
        main_loss_epoch_sum: float = 0.0
        disruption_aux_loss_epoch_sum: float = 0.0
        lineage_aux_loss_epoch_sum: float = 0.0
        mic_aux_loss_epoch_sum: float = 0.0
        contrastive_loss_epoch_sum: float = 0.0
        aug_loss_epoch_sum: float = 0.0
        aug_loss_steps: int = 0
        metric_steps: int = 0
        aug_preds_list: List[float] = []
        aug_labels_list: List[int] = []
        
        desc_prefix = str(run_label) if run_label else 'Train'
        for step_idx, batch in enumerate(tqdm(
            train_loader,
            desc=f"[GPU {gpu_label}] {desc_prefix}: Epoch {epoch+1}/{epochs}",
            ncols=100, leave=False,
            disable=_tqdm_disable_for_logging(),
        )):
            if step_idx == 0:
                optimizer.zero_grad(set_to_none=True)

            batch_dev = _prepare_batch_to_device(batch, device)
            gene_input_ids_list = batch_dev['gene_input_ids_list']
            gene_attention_masks_list = batch_dev['gene_attention_masks_list']
            gene_position_ids_list = batch_dev['gene_position_ids_list']
            gene_weights_list = batch_dev['gene_weights_list']
            gene_aa_ref_ids_list = batch_dev['gene_aa_ref_ids_list']
            gene_aa_alt_ids_list = batch_dev['gene_aa_alt_ids_list']
            gene_event_type_ids_list = batch_dev['gene_event_type_ids_list']
            gene_nt_signature_ids_list = batch_dev['gene_nt_signature_ids_list']
            gene_af_values_list = batch_dev.get('gene_af_values_list')
            gene_af_missing_list = batch_dev.get('gene_af_missing_list')
            gene_tag_ids_list = batch_dev['gene_tag_ids_list']
            labels = batch_dev['labels']
            strain_ids_train = batch_dev.get('strain_ids', [])
            lineage_ids = batch_dev['lineage_ids']
            lof_labels = batch_dev['lof_labels']
            mic_available = batch_dev['mic_available']
            mic_log2_target = batch_dev['mic_log2']
            with autocast('cuda', enabled=use_amp):
                logits, aux = model(
                    gene_input_ids_list, gene_attention_masks_list,
                    gene_position_ids_list=gene_position_ids_list,
                    gene_weights_list=gene_weights_list,
                    gene_aa_ref_ids_list=gene_aa_ref_ids_list,
                    gene_aa_alt_ids_list=gene_aa_alt_ids_list,
                    gene_event_type_ids_list=gene_event_type_ids_list,
                    gene_nt_signature_ids_list=gene_nt_signature_ids_list,
                    gene_af_values_list=gene_af_values_list,
                    gene_af_missing_list=gene_af_missing_list,
                    gene_tag_ids_list=gene_tag_ids_list,
                    lineage_ids=lineage_ids,
                )
                
                sr_mask = (labels == 0) | (labels == 1)
                labels_for_task = torch.where(sr_mask, labels, torch.zeros_like(labels))
                task_loss = _compute_train_loss(
                    logits, labels_for_task, class_weights=class_weights,
                    pos_weight_override=global_bce_pos_weight, reduction='none',
                    focal_gamma=focal_gamma,
                )

                # Mask of augmented samples (backward compatible: Phase 2 may still contain augmented samples)
                aug_mask_train = torch.tensor(
                    [bool(sid and (str(sid).startswith('AugOnline_') or str(sid).startswith('AugSample_'))) for sid in (strain_ids_train or [])],
                    device=labels.device, dtype=torch.bool,
                )
                # Weighted BCE with augmented-sample weights
                if torch.any(sr_mask):
                    weights = torch.ones(task_loss[sr_mask].shape, device=labels.device)
                    # Augmented-sample weights (backward compatible)
                    aug_in_bce = aug_mask_train[sr_mask]
                    if torch.any(aug_in_bce):
                        weights[aug_in_bce] = aug_weight
                    main_loss = (task_loss[sr_mask] * weights).sum() / weights.sum()
                else:
                    main_loss = torch.tensor(0.0, device=labels.device)
                loss = main_loss

                # Augmented-sample loss for monitoring only (unweighted raw BCE)
                aug_loss_val = torch.tensor(0.0, device=labels.device)
                if torch.any(aug_mask_train & sr_mask):
                    aug_loss_val = task_loss[aug_mask_train & sr_mask].mean()

                # Gene-disruption auxiliary loss (MSE regression, replaces LoF classification)
                disruption_aux_loss = torch.tensor(0.0, device=labels.device)
                disruption_pred = aux.get('gene_disruption_pred')
                if disruption_aux_weight > 0.0 and disruption_pred is not None:
                    disruption_targets = batch_dev.get('gene_disruption_scores')
                    if disruption_targets is not None:
                        disruption_valid = sr_mask
                        if torch.any(disruption_valid):
                            disruption_aux_loss = F.mse_loss(
                                disruption_pred[disruption_valid],
                                disruption_targets[disruption_valid],
                                reduction='mean',
                            )

                # Lineage loss
                lineage_aux_loss = torch.tensor(0.0, device=labels.device)
                simple_lineage_logits = aux.get('simple_lineage_logits')
                if lineage_aux_weight > 0.0 and simple_lineage_logits is not None:
                    lineage_valid = (lineage_ids >= 1) & (lineage_ids <= 4) & ((labels == 0) | (labels == 1))
                    if torch.any(lineage_valid):
                        lineage_aux_loss = F.cross_entropy(
                            simple_lineage_logits[lineage_valid], lineage_ids[lineage_valid], reduction='mean')

                # MIC loss
                mic_aux_loss = torch.tensor(0.0, device=labels.device)
                mic_pred = aux.get('mic_pred')
                if mic_pred is not None:
                    mic_mask = (labels <= 2) & (mic_available > 0.5) & torch.isfinite(mic_log2_target)
                    if torch.any(mic_mask):
                        mic_aux_loss = F.smooth_l1_loss(mic_pred[mic_mask], mic_log2_target[mic_mask], reduction='mean')

                loss = (
                    main_loss
                    + disruption_aux_weight * disruption_aux_loss
                    + lineage_aux_weight * lineage_aux_loss
                    + mic_aux_weight * mic_aux_loss
                )

                # SupCon (label-based pairing)
                contrastive_loss_val = torch.tensor(0.0, device=labels.device)
                if contrastive_weight > 0.0:
                    z1 = aux.get('simple_fused_repr')
                    if z1 is not None:
                        sr_contrast_mask = sr_mask
                        z_proj = model.contrastive_proj(z1[sr_contrast_mask]) if torch.any(sr_contrast_mask) else None
                        if z_proj is not None:
                            labels_for_supcon = labels[sr_contrast_mask]
                        else:
                            labels_for_supcon = None

                        # Label-pairing mask (includes cross-pairs from latent-space augmentation)
                        if z_proj is not None and labels_for_supcon is not None:
                            contrastive_loss_val = supervised_contrastive_loss(
                                z_proj, labels_for_supcon,
                                temperature=contrastive_temperature,
                                custom_pos_mask=None,
                            )
                            loss = loss + contrastive_weight * contrastive_loss_val

                main_loss_epoch_sum += float(main_loss.detach().item())
                if aug_loss_val.item() > 0:
                    aug_loss_epoch_sum += float(aug_loss_val.detach().item())
                    aug_loss_steps += 1
                disruption_aux_loss_epoch_sum += float(disruption_aux_loss.detach().item())
                lineage_aux_loss_epoch_sum += float(lineage_aux_loss.detach().item())
                mic_aux_loss_epoch_sum += float(mic_aux_loss.detach().item())
                if contrastive_weight > 0.0:
                    contrastive_loss_epoch_sum += float(contrastive_loss_val.detach().item())
                metric_steps += 1

                # Collect predictions on augmented samples for epoch-level AugAcc
                if torch.any(aug_mask_train):
                    aug_probs_batch = F.softmax(logits[aug_mask_train], dim=-1)[:, 1].detach().cpu().numpy()
                    aug_labels_batch = (labels[aug_mask_train] == 1).int().cpu().numpy()
                    aug_preds_list.extend(aug_probs_batch.tolist())
                    aug_labels_list.extend(aug_labels_batch.tolist())

                loss = loss / max(1, grad_accum_steps)

            scaler.scale(loss).backward()
            if (step_idx + 1) % max(1, grad_accum_steps) == 0:
                scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                scaler.step(optimizer)
                scaler.update()
                optimizer.zero_grad(set_to_none=True)
                if scheduler_state is not None and scheduler_state.get('step_mode') == 'batch':
                    scheduler.step()
            
            total_loss += loss.item()
            optimized_step_count += 1
            train_step_losses.append(float(loss.item()))
            train_global_steps.append(int(global_step))
            global_step += 1
        
        # ── End of epoch: dedicated forward pass over augmented samples so none are skipped ──
        aug_indices = [i for i, s in enumerate(train_dataset.strains_data)
                       if str(s.get('strain_id', '')).startswith(('AugOnline_', 'AugSample_'))]
        if aug_indices:
            from torch.utils.data import Subset
            aug_subset = Subset(train_dataset, aug_indices)
            aug_loader = DataLoader(aug_subset, batch_size=min(len(aug_indices), batch_size),
                                     collate_fn=collate_fn, shuffle=True)
            for aug_batch in aug_loader:
                aug_batch_dev = _prepare_batch_to_device(aug_batch, device)
                aug_dedicated_loss = None
                with autocast('cuda', enabled=use_amp):
                    aug_logits, _ = model(
                        aug_batch_dev['gene_input_ids_list'], aug_batch_dev['gene_attention_masks_list'],
                        gene_position_ids_list=aug_batch_dev['gene_position_ids_list'],
                        gene_weights_list=aug_batch_dev['gene_weights_list'],
                        gene_aa_ref_ids_list=aug_batch_dev['gene_aa_ref_ids_list'],
                        gene_aa_alt_ids_list=aug_batch_dev['gene_aa_alt_ids_list'],
                        gene_event_type_ids_list=aug_batch_dev['gene_event_type_ids_list'],
                        gene_nt_signature_ids_list=aug_batch_dev['gene_nt_signature_ids_list'],
                        gene_af_values_list=aug_batch_dev.get('gene_af_values_list'),
                        gene_af_missing_list=aug_batch_dev.get('gene_af_missing_list'),
                        gene_tag_ids_list=aug_batch_dev['gene_tag_ids_list'],
                        lineage_ids=aug_batch_dev['lineage_ids'],
                    )
                    aug_labels_dev = aug_batch_dev['labels']
                    aug_bce_mask = (aug_labels_dev == 0) | (aug_labels_dev == 1)
                    if torch.any(aug_bce_mask):
                        aug_labels_for_task = torch.where(aug_bce_mask, aug_labels_dev, torch.zeros_like(aug_labels_dev))
                        aug_task_loss = _compute_train_loss(
                            aug_logits, aug_labels_for_task, class_weights=class_weights,
                            pos_weight_override=global_bce_pos_weight, reduction='none',
                            focal_gamma=focal_gamma,
                        )
                        aug_dedicated_loss = aug_task_loss[aug_bce_mask].mean()
                if aug_dedicated_loss is None:
                    continue
                scaler.scale(aug_dedicated_loss / max(1, grad_accum_steps)).backward()
                scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                scaler.step(optimizer)
                scaler.update()
                optimizer.zero_grad(set_to_none=True)
                if scheduler_state is not None and scheduler_state.get('step_mode') == 'batch':
                    scheduler.step()
                global_step += 1
        # ── end epoch-end aug pass ──
        
        avg_train_loss = total_loss / max(1, optimized_step_count)
        val_metrics = None

        if val_loader is not None:
            val_metrics = evaluate_model(model, val_loader, device, class_weights=class_weights,
                                          focal_gamma=focal_gamma)
            val_losses.append(float(val_metrics['loss']))

        expert_train_metrics = None
        if metric_steps > 0:
            expert_train_metrics = {
                'main_loss': float(main_loss_epoch_sum / metric_steps),
                'disruption_aux_loss': float(disruption_aux_loss_epoch_sum / metric_steps),
                'lineage_aux_loss': float(lineage_aux_loss_epoch_sum / metric_steps),
                'mic_aux_loss': float(mic_aux_loss_epoch_sum / metric_steps),
                'contrastive_loss': float(contrastive_loss_epoch_sum / metric_steps),
                'aug_loss': float(aug_loss_epoch_sum / max(1, aug_loss_steps)) if aug_loss_steps > 0 else 0.0,
            }

        train_losses.append(float(avg_train_loss))
        print(f"Epoch {epoch + 1}")

        # Compute train-set metrics for logging (show train metrics, suppress val metrics in console)
        train_eval_metrics = evaluate_model(
            model,
            train_loader,
            device,
            class_weights=class_weights,
            focal_gamma=focal_gamma,
        )

        # Compute augmented-sample training accuracy
        train_aug_acc = float('nan')
        train_aug_n = len(aug_preds_list)
        if train_aug_n > 0:
            aug_preds_arr = np.array(aug_preds_list)
            aug_labels_arr = np.array(aug_labels_list)
            train_aug_acc = float((((aug_preds_arr > 0.5) == aug_labels_arr)).mean())

        if suppress_validation_metrics_in_logs:
            aug_str = f" AugLoss={expert_train_metrics['aug_loss']:.4f}" if expert_train_metrics and expert_train_metrics.get('aug_loss', 0) > 0 else ""
            aug_str += f" AugAcc={train_aug_acc:.4f}(n={train_aug_n})" if train_aug_n > 0 else ""
            print("    Train: " + _format_main_epoch_metrics(
                train_eval_metrics.get('loss'),
                train_eval_metrics.get('auroc', train_eval_metrics.get('auc')),
                train_eval_metrics.get('accuracy', train_eval_metrics.get('acc')),
                train_eval_metrics.get('f1'),
            ) + aug_str)
            if expert_train_metrics is not None:
                print(f"    TrainAux: MainLoss={expert_train_metrics['main_loss']:.4f}; "
                      f"DisruptionAux={expert_train_metrics['disruption_aux_loss']:.4f}; "
                      f"LineageAux={expert_train_metrics['lineage_aux_loss']:.4f}; "
                      f"MicAux={expert_train_metrics['mic_aux_loss']:.4f}")
        elif val_metrics is not None:
            aug_str = f" AugLoss={expert_train_metrics['aug_loss']:.4f}" if expert_train_metrics and expert_train_metrics.get('aug_loss', 0) > 0 else ""
            aug_str += f" AugAcc={train_aug_acc:.4f}(n={train_aug_n})" if train_aug_n > 0 else ""
            print("    Train: " + _format_main_epoch_metrics(
                train_eval_metrics.get('loss'),
                train_eval_metrics.get('auroc', train_eval_metrics.get('auc')),
                train_eval_metrics.get('accuracy', train_eval_metrics.get('acc')),
                train_eval_metrics.get('f1'),
            ) + aug_str)
            print("    Val: " + _format_main_epoch_metrics(
                val_metrics.get('loss'),
                val_metrics.get('auroc', val_metrics.get('auc')),
                val_metrics.get('accuracy', val_metrics.get('acc')),
                val_metrics.get('f1'),
            ))
            if expert_train_metrics is not None:
                print(f"    TrainAux: MainLoss={expert_train_metrics['main_loss']:.4f}; "
                      f"DisruptionAux={expert_train_metrics['disruption_aux_loss']:.4f}; "
                      f"LineageAux={expert_train_metrics['lineage_aux_loss']:.4f}; "
                      f"MicAux={expert_train_metrics['mic_aux_loss']:.4f}")
        else:
            aug_str = f" AugLoss={expert_train_metrics['aug_loss']:.4f}" if expert_train_metrics and expert_train_metrics.get('aug_loss', 0) > 0 else ""
            aug_str += f" AugAcc={train_aug_acc:.4f}(n={train_aug_n})" if train_aug_n > 0 else ""
            print("    Train: " + _format_main_epoch_metrics(
                train_eval_metrics.get('loss'),
                train_eval_metrics.get('auroc', train_eval_metrics.get('auc')),
                train_eval_metrics.get('accuracy', train_eval_metrics.get('acc')),
                train_eval_metrics.get('f1'),
            ) + aug_str)
            if expert_train_metrics is not None:
                print(f"    TrainAux: MainLoss={expert_train_metrics['main_loss']:.4f}; "
                      f"DisruptionAux={expert_train_metrics['disruption_aux_loss']:.4f}; "
                      f"LineageAux={expert_train_metrics['lineage_aux_loss']:.4f}; "
                      f"MicAux={expert_train_metrics['mic_aux_loss']:.4f}")

        epoch_elapsed = time.time() - epoch_start_time
        elapsed_total = time.time() - train_loop_start_time
        avg_epoch_elapsed = elapsed_total / float(epoch + 1)
        remaining_epochs = max(0, int(epochs - (epoch + 1)))
        eta_seconds = remaining_epochs * avg_epoch_elapsed
        print(
            f"    EpochTime={epoch_elapsed:.2f}s; "
            f"Progress={epoch + 1}/{epochs} ({(epoch + 1) / max(1, epochs):.1%}); "
            f"Elapsed: {_format_seconds(elapsed_total)}; ETA: {_format_seconds(eta_seconds)}"
        )

        if val_metrics is not None:
            current_auc = float(val_metrics.get('auc', 0.0))
            if current_auc > best_val_auc:
                best_val_auc = current_auc
                best_epoch_1based = int(epoch + 1)
                best_state_dict = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
                patience_counter = 0
                print(f"  Best validation AUROC updated to {best_val_auc:.4f} at epoch {best_epoch_1based}")
            else:
                patience_counter += 1
                print(
                    f"  No improvement (patience {patience_counter}/{patience}); "
                    f"best validation AUROC={best_val_auc:.4f}"
                )
                if patience_counter >= patience:
                    print(f"  Early stopping triggered at epoch {epoch + 1}")
                    break
        else:
            best_epoch_1based = int(epoch + 1)
            print("  No validation set available; skipping early stopping.")

    # Restore best checkpoint
    if val_loader is not None and best_state_dict is not None:
        model.load_state_dict(best_state_dict)
        best_epoch_1based = int(best_epoch_1based)
        best_val_auc = float(best_val_auc)
        print(f"Restored best model weights (validation AUROC={best_val_auc:.4f}, epoch={best_epoch_1based})")

    model_path: Optional[Path] = None
    analysis_path: Optional[Path] = None
    # Save the best model
    if persist_artifacts:
        if experiment_paths is None:
            experiment_paths = build_experiment_paths(str(_PACKAGE_ROOT / 'models'), resolve_experiment_variant())

        model_dir = experiment_paths['model_weights']
        model_dir.mkdir(parents=True, exist_ok=True)
        raw_drug_name = 'unknown'
        raw_dataset_name = 'unknown'
        if extra_metadata:
            raw_drug_name = str(extra_metadata.get('drug', 'unknown'))
            raw_dataset_name = str(extra_metadata.get('dataset', 'unknown'))
        drug_name = raw_drug_name.replace('/', '-').replace(' ', '')
        dataset_name = raw_dataset_name.replace('/', '-').replace(' ', '')
        timestamp = datetime.now().strftime('%Y%m%d%H%M')
        model_filename = f"{drug_name}_{dataset_name}_{timestamp}{output_suffix}.pth"
        model_path = model_dir / model_filename
        torch.save(model.state_dict(), model_path)
        print(f"Model weights saved to {model_path}")

        # === Save the model architecture config JSON so predict_moe.py can rebuild the exact model ===
        try:
            config = _build_model_config_dict(
                model, aa_init=aa_init_strategy, esm2_path=esm2_path,
                data_loader_config=data_loader_config,
            )
            _save_model_config_json(config, experiment_paths['root'])
        except Exception as e:
            print(f"[warn] Failed to save model_config.json: {e}")

        # Data saved for downstream analysis
        encoder_hidden_dim = getattr(getattr(model.gene_encoder, 'config', None), 'hidden_size', None)
        if encoder_hidden_dim is None and hasattr(model.gene_encoder, 'hidden_size'):
            encoder_hidden_dim = model.gene_encoder.hidden_size
        if encoder_hidden_dim is None:
            encoder_hidden_dim = 512

        split_data = split_data or {}
        train_split = split_data.get('train', [])
        val_split = split_data.get('val', [])
        test_split = split_data.get('test', [])

        analysis_data = {
            'token_vocab': feature_vocabs['token_vocab'],
            'feature_vocabs': {
                'aa_ref_vocab': feature_vocabs['aa_ref_vocab'],
                'aa_alt_vocab': feature_vocabs['aa_alt_vocab'],
                'event_type_vocab': feature_vocabs['event_type_vocab'],
                'nt_signature_vocab': feature_vocabs['nt_signature_vocab'],
            },
            'genes': genes_metadata if genes_metadata is not None else [],
            'sample_files': sample_files_metadata if sample_files_metadata is not None else [],
            'vocab_size': int(feature_vocabs['token_vocab_size']),
            'hidden_size': int(encoder_hidden_dim),
            'encoder_type': 'lightweight',
            'all_strains_data': all_strains_data_metadata if all_strains_data_metadata is not None else [],
            'model_path': str(model_path),
            'lr_method': 'linear',
            'output_suffix': output_suffix,
            'train_global_steps': train_global_steps,
            'train_step_losses': train_step_losses,
            'best_epoch': int(best_epoch_1based),
            'best_val_auc': float(best_val_auc) if np.isfinite(best_val_auc) else None,
            'phase_schedule': {
                'single_stage': True,
            },
            'auxiliary_tasks': {
                'gene_disruption': bool(disruption_aux_weight > 0.0),
                'lineage_prediction': bool(lineage_aux_weight > 0.0),
                'mic_regression': bool(mic_aux_weight > 0.0),
            },
            'auxiliary_loss_weights': {
                'disruption': float(disruption_aux_weight),
                'lineage': float(lineage_aux_weight),
                'mic': float(mic_aux_weight),
            },
            'contrastive_learning': {
                'enabled': bool(contrastive_weight > 0.0),
                'weight': float(contrastive_weight),
                'temperature': float(contrastive_temperature),
                'method': 'supcon_single_pass',
                'proj_dim': 128,
            },
        }
        # Save the exact data split so interpretability analyses can report on test only and compare against train/val.
        analysis_data['split_ids'] = {
            'train': [d.get('strain_id') for d in train_split],
            'val': [d.get('strain_id') for d in val_split],
            'test': [d.get('strain_id') for d in test_split],
        }
        split_map: Dict[str, str] = {}
        for sid in analysis_data['split_ids']['train']:
            if sid is not None:
                split_map[str(sid)] = 'train'
        for sid in analysis_data['split_ids']['val']:
            if sid is not None:
                split_map[str(sid)] = 'val'
        for sid in analysis_data['split_ids']['test']:
            if sid is not None:
                split_map[str(sid)] = 'test'
        analysis_data['split_by_strain'] = split_map
        if extra_metadata:
            analysis_data.update(extra_metadata)
        analysis_root = experiment_paths['analysis_data']
        drug_slug = slugify(raw_drug_name)
        dataset_slug = slugify(raw_dataset_name)
        analysis_dir = analysis_root / drug_slug / dataset_slug
        analysis_dir.mkdir(parents=True, exist_ok=True)
        analysis_path = analysis_dir / f"analysis_data{output_suffix}.pth"
        analysis_data['analysis_data_path'] = str(analysis_path)
        torch.save(analysis_data, analysis_path)
        print(f"Model and analysis data saved to {analysis_path}")

        if train_losses and val_losses:
            plot_dir = experiment_paths['training_curves'] / drug_slug / dataset_slug
            plot_dir.mkdir(parents=True, exist_ok=True)
            plot_path = plot_dir / f"loss_curve{output_suffix}.png"
            epochs_axis = range(1, len(train_losses) + 1)
            epochs_trained = len(train_losses)
            plt.figure(figsize=(8, 5))
            plt.plot(epochs_axis, train_losses, marker='o', linewidth=2, label='Train Loss')
            plt.plot(epochs_axis, val_losses, marker='s', linewidth=2, label='Val Loss')

            plt.title(f"Loss Curves - {raw_drug_name} ({raw_dataset_name})")
            plt.xlabel('Epoch')
            plt.ylabel('Loss')
            plt.grid(True, linestyle='--', alpha=0.4)
            plt.legend(frameon=False)
            plt.tight_layout()
            plt.savefig(plot_path, dpi=300)
            plt.close()
            print(f"Training loss curve saved to {plot_path}")

        if train_global_steps and train_step_losses:
            plot_dir = experiment_paths['training_curves'] / drug_slug / dataset_slug
            plot_dir.mkdir(parents=True, exist_ok=True)
            step_plot_path = plot_dir / f"step_loss_curve{output_suffix}.png"
            max_step = max(train_global_steps)
            plt.figure(figsize=(8, 5))
            plt.plot(train_global_steps, train_step_losses, linewidth=1.0, alpha=0.8, label='Train Step Loss')

            # light smoothing for readability (moving average)
            window = max(1, min(50, len(train_step_losses) // 20))
            if window >= 5 and len(train_step_losses) >= window:
                kernel = np.ones(window, dtype=float) / float(window)
                smoothed = np.convolve(np.asarray(train_step_losses, dtype=float), kernel, mode='valid')
                smoothed_steps = train_global_steps[window - 1:]
                plt.plot(smoothed_steps, smoothed, linewidth=2.0, label=f'Smoothed({window})')

            plt.title(f"Step Loss Curve - {raw_drug_name} ({raw_dataset_name})")
            plt.xlabel('Global Step')
            plt.ylabel('Loss')
            plt.grid(True, linestyle='--', alpha=0.4)
            plt.legend(frameon=False)
            plt.tight_layout()
            plt.savefig(step_plot_path, dpi=300)
            plt.close()
            print(f"Step-level training loss curve saved to {step_plot_path}")

    if best_epoch_1based <= 0:
        best_epoch_1based = max(1, int(len(train_losses)))

    training_info = {
        'epochs_trained': int(len(train_losses)),
        'best_epoch': int(best_epoch_1based),
        'best_val_auc': float(best_val_auc) if np.isfinite(best_val_auc) else float('nan'),
        'model_path': str(model_path) if model_path is not None else None,
        'analysis_data_path': str(analysis_path) if analysis_path is not None else None,
    }

    if return_training_info:
        return model, training_info
    return model

def evaluate_model(
    model,
    val_loader,
    device,
    class_weights: Optional[torch.Tensor] = None,
    return_raw: bool = False,
    focal_gamma: float = 1.0,
):
    """Evaluate model performance."""
    model.eval()
    all_labels, all_preds, all_probs = [], [], []
    total_loss = 0
    all_sample_losses: List[float] = []
    all_strain_ids: List[Optional[str]] = []
    all_mic_preds: List[float] = []
    all_mic_targets: List[float] = []
    all_mic_avails: List[float] = []
    
    if class_weights is not None:
        class_weights = class_weights.to(device)
    eval_bce_pos_weight = _derive_pos_weight_from_class_weights(class_weights)

    with torch.no_grad():
        for batch in tqdm(val_loader, desc="Evaluating", ncols=100, leave=False, disable=_tqdm_disable_for_logging()):
            strain_ids = batch.get('strain_ids', [None] * len(batch['labels']))
            batch_dev = _prepare_batch_to_device(batch, device)
            labels = batch_dev['labels']

            logits, _aux = model(
                batch_dev['gene_input_ids_list'], batch_dev['gene_attention_masks_list'],
                gene_position_ids_list=batch_dev['gene_position_ids_list'],
                gene_weights_list=batch_dev['gene_weights_list'],
                gene_aa_ref_ids_list=batch_dev['gene_aa_ref_ids_list'],
                gene_aa_alt_ids_list=batch_dev['gene_aa_alt_ids_list'],
                gene_event_type_ids_list=batch_dev['gene_event_type_ids_list'],
                gene_nt_signature_ids_list=batch_dev['gene_nt_signature_ids_list'],
                gene_af_values_list=batch_dev.get('gene_af_values_list'),
                gene_af_missing_list=batch_dev.get('gene_af_missing_list'),
                gene_tag_ids_list=batch_dev['gene_tag_ids_list'],
                lineage_ids=batch_dev['lineage_ids'],
            )

            eval_bce_mask = (labels == 0) | (labels == 1)
            labels_for_eval_loss = torch.where(eval_bce_mask, labels, torch.zeros_like(labels))
            loss_vec = _compute_train_loss(logits, labels_for_eval_loss, class_weights=class_weights,
                                            pos_weight_override=eval_bce_pos_weight, reduction='none',
                                            focal_gamma=focal_gamma)
            loss = loss_vec[eval_bce_mask].mean() if torch.any(eval_bce_mask) else torch.tensor(0.0, device=labels.device)
            total_loss += loss.item()
            all_sample_losses.extend(loss_vec.detach().cpu().numpy().tolist())
            all_strain_ids.extend(strain_ids)
            
            binary_logits = logits[:, 1] - logits[:, 0] if logits.ndim == 2 and logits.shape[-1] >= 2 else logits.squeeze(-1)
            probs = torch.sigmoid(binary_logits).cpu().numpy()
            preds = (probs >= 0.5).astype(int)
            labels_cpu = labels.cpu().numpy()
            
            all_labels.extend(labels_cpu)
            all_preds.extend(preds)
            all_probs.extend(probs)
            # [micpatch] Collect MIC regression-head outputs and targets
            if isinstance(_aux, dict) and _aux.get('mic_pred') is not None:
                mp = _aux['mic_pred'].detach().cpu().numpy().astype(float)
            else:
                mp = np.full(labels_cpu.shape[0], np.nan)
            mt = batch_dev.get('mic_log2')
            ma = batch_dev.get('mic_available')
            mt = mt.detach().cpu().numpy().astype(float) if mt is not None else np.full(labels_cpu.shape[0], np.nan)
            ma = ma.detach().cpu().numpy().astype(float) if ma is not None else np.zeros(labels_cpu.shape[0])
            all_mic_preds.extend(mp.tolist())
            all_mic_targets.extend(mt.tolist())
            all_mic_avails.extend(ma.tolist())
    
    y_true = np.asarray(all_labels, dtype=float)
    y_pred = np.asarray(all_preds, dtype=int)
    y_prob = np.asarray(all_probs, dtype=float)
    sample_losses_np = np.asarray(all_sample_losses, dtype=float)
    metrics = _build_eval_metrics(y_true, y_pred, y_prob, sample_losses_np)

    # Metrics on the augmented-sample subset (soft labels binarised: >0.5 -> R)
    aug_idx = np.array([bool(sid and (str(sid).startswith('AugOnline_') or str(sid).startswith('AugSample_'))) for sid in all_strain_ids])
    if np.any(aug_idx):
        aug_y_true_float = y_true[aug_idx]
        aug_y_true_binary = (aug_y_true_float > 0.5).astype(int)
        aug_y_pred = y_pred[aug_idx]
        aug_y_prob = y_prob[aug_idx]
        aug_metrics = _compute_binary_metrics_from_arrays(aug_y_true_binary, aug_y_pred, aug_y_prob)
        metrics['aug_acc'] = aug_metrics['acc']
        metrics['aug_n'] = int(np.sum(aug_idx))
    else:
        metrics['aug_acc'] = float('nan')
        metrics['aug_n'] = 0

    if return_raw:
        return metrics, {'y_true': y_true, 'y_pred': y_pred, 'y_prob': y_prob,
                         'sample_losses': sample_losses_np,
                         'strain_ids': np.asarray(all_strain_ids, dtype=object),
                         'mic_pred': np.asarray(all_mic_preds, dtype=float),
                         'mic_log2': np.asarray(all_mic_targets, dtype=float),
                         'mic_available': np.asarray(all_mic_avails, dtype=float)}
    return metrics

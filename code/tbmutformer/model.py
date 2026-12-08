import sys, os, os as _os
_SCRIPT_DIR = _os.path.dirname(_os.path.abspath(__file__))
if _SCRIPT_DIR not in sys.path:
    sys.path.insert(0, _SCRIPT_DIR)

from config import *
from aa_init import *

"""Model architecture: encoders, position encoding, drug resistance model."""
import math, json
from typing import List, Dict, Any, Tuple, Optional
from pathlib import Path
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader, Sampler
import random


__all__ = [
    'AbsoluteGenomicPositionEncoding',
    'ClassBalancedBatchSampler',
    'GeneSegmentDataset',
    'GeneSegmentDrugResistanceModel',
    'LightweightGeneEncoder',
    'RBFGenomicPositionEncoding',
    '_build_model_config_dict',
    '_prepare_batch_to_device',
    '_save_model_config_json',
    'collate_fn',
]

class ClassBalancedBatchSampler(Sampler):
    """Class-aware batch sampler that guarantees enough positive pairs per batch for contrastive learning.
    
    On imbalanced datasets (e.g. unequal R/S counts), every batch contains a sufficient
    share of the minority class, so contrastive learning has enough same-class pairs.
    
    Samples carrying augment_source_idx are placed in the same batch as their source sample where possible.
    """
    
    def __init__(self, dataset, batch_size: int, target_r_ratio: float = 0.3, seed: int = 42):
        """
        Args:
            dataset: GeneSegmentDataset instance
            batch_size: batch size
            target_r_ratio: target fraction of R (resistant) samples per batch, clipped to [0.1, 0.9]
            seed: random seed
        """
        self.dataset = dataset
        self.batch_size = batch_size
        self.target_r_ratio = max(0.1, min(0.9, target_r_ratio))
        self.seed = seed
        
        self.all_r_indices = []
        self.all_s_indices = []
        self.other_indices = []
        self.paired_units = []
        self.paired_aug_indices = set()
        self.paired_source_indices = set()
        for idx, strain_data in enumerate(dataset.strains_data):
            label_bin = strain_data.get('label_bin', -1)
            try:
                label_bin = int(label_bin)
            except (TypeError, ValueError):
                label_bin = -1
            if label_bin == 1:
                self.all_r_indices.append(idx)
            elif label_bin == 0:
                self.all_s_indices.append(idx)
            else:
                self.other_indices.append(idx)

            source_idx_raw = strain_data.get('augment_source_idx', None)
            if source_idx_raw is None:
                continue
            try:
                source_idx = int(source_idx_raw)
            except (TypeError, ValueError):
                continue
            if source_idx < 0 or source_idx >= len(dataset.strains_data):
                continue
            self.paired_units.append((source_idx, idx))
            self.paired_aug_indices.add(idx)
            self.paired_source_indices.add(source_idx)

        # Augmented samples are removed from the regular pools; source samples stay in the S pool to fill batches
        self.r_indices = [idx for idx in self.all_r_indices if idx not in self.paired_aug_indices]
        self.s_indices = list(self.all_s_indices)
        self.other_indices = [idx for idx in self.other_indices if idx not in self.paired_aug_indices]

        if not self.all_r_indices or not self.all_s_indices:
            raise ValueError(
                f"Imbalanced data: {len(self.all_r_indices)} R samples, "
                f"{len(self.all_s_indices)} S samples. Both classes must be present."
            )
        
        self.r_per_batch = max(1, int(self.batch_size * self.target_r_ratio))
        self.s_per_batch = self.batch_size - self.r_per_batch
        self.has_pair_units = len(self.paired_units) > 0
        if self.has_pair_units and self.batch_size < 2:
            raise ValueError('batch_size must be at least 2 so augmented samples and source samples can be placed in the same batch')

    def _take_from_pool(self, pool: List[int], cursor: int, count: int) -> Tuple[List[int], int]:
        if count <= 0 or not pool:
            return [], cursor
        items: List[int] = []
        for _ in range(count):
            items.append(pool[cursor % len(pool)])
            cursor += 1
        return items, cursor
    
    def __iter__(self):
        """Yield batch indices."""
        rng = np.random.RandomState(self.seed)
        r_shuffled = list(rng.permutation(self.r_indices)) if self.r_indices else []
        s_shuffled = list(rng.permutation(self.s_indices)) if self.s_indices else []
        other_shuffled = list(rng.permutation(self.other_indices)) if self.other_indices else []
        pair_order = list(rng.permutation(len(self.paired_units))) if self.paired_units else []

        # Spread augmented/source pairs across batches, keeping the batch count consistent with the random shuffle
        n_batches = len(self)
        pairs_per_batch = max(1, int(math.ceil(len(pair_order) / max(1, n_batches)))) if pair_order else 0

        r_idx = 0
        s_idx = 0
        other_idx = 0
        pair_idx = 0

        for _ in range(n_batches):
            batch = []

            # Place up to pairs_per_batch augmented pairs in each batch
            n_pairs_this_batch = 0
            while pair_idx < len(pair_order) and n_pairs_this_batch < pairs_per_batch and len(batch) + 2 <= self.batch_size:
                source_idx, aug_idx = self.paired_units[pair_order[pair_idx]]
                batch.extend([source_idx, aug_idx])
                pair_idx += 1
                n_pairs_this_batch += 1

            remaining_slots = self.batch_size - len(batch)
            # All placed augmented samples are R, so they count against the R quota
            target_r = max(0, self.r_per_batch - n_pairs_this_batch)
            target_r = min(target_r, remaining_slots)
            target_s = remaining_slots - target_r

            extra_r, r_idx = self._take_from_pool(r_shuffled, r_idx, target_r)
            extra_s, s_idx = self._take_from_pool(s_shuffled, s_idx, target_s)
            batch.extend(extra_r)
            batch.extend(extra_s)

            # Fill any remaining slots from whichever pool is still available
            while len(batch) < self.batch_size:
                if r_shuffled:
                    extra_r, r_idx = self._take_from_pool(r_shuffled, r_idx, 1)
                    batch.extend(extra_r)
                elif s_shuffled:
                    extra_s, s_idx = self._take_from_pool(s_shuffled, s_idx, 1)
                    batch.extend(extra_s)
                elif other_shuffled:
                    extra_other, other_idx = self._take_from_pool(other_shuffled, other_idx, 1)
                    batch.extend(extra_other)
                elif self.paired_units:
                    source_idx, aug_idx = self.paired_units[pair_order[pair_idx % len(pair_order)]]
                    pair_idx += 1
                    batch.extend([source_idx, aug_idx])
                else:
                    break
            
            if len(batch) == self.batch_size:
                yield batch
    
    def __len__(self) -> int:
        total = len(self.dataset)
        return int(math.ceil(total / self.batch_size))

class GeneSegmentDataset(Dataset):
    def __init__(self, strains_data, unknown_lineage_idx: int = 0, use_flat_sequence: bool = False):
        self.strains_data = strains_data
        self.unknown_lineage_idx = unknown_lineage_idx
        self.use_flat_sequence = bool(use_flat_sequence)
    
    def __len__(self):
        return len(self.strains_data)
    
    def __getitem__(self, idx):
        strain_data = self.strains_data[idx]

        segments_key = 'flat_gene_segments' if self.use_flat_sequence and strain_data.get('flat_gene_segments') else 'gene_segments'
        
        gene_input_ids = []
        gene_attention_masks = []
        gene_position_ids = []
        gene_weights = []
        gene_aa_ref_ids = []
        gene_aa_alt_ids = []
        gene_event_type_ids = []
        gene_nt_signature_ids = []
        gene_af_values = []
        gene_af_missing = []
        gene_tag_ids = []
        gene_names = []
        
        for segment in strain_data[segments_key]:
            gene_input_ids.append(torch.tensor(segment['input_ids'], dtype=torch.long))
            gene_attention_masks.append(torch.tensor(segment['attention_mask'], dtype=torch.long))
            gene_position_ids.append(torch.tensor(segment['position_ids'], dtype=torch.long))
            gene_weights.append(torch.tensor(segment.get('weight', 1.0), dtype=torch.float))
            # Backward compatibility with older data: missing feature channels fall back to pad id 0
            seq_len = len(segment['input_ids'])
            gene_aa_ref_ids.append(torch.tensor(segment.get('aa_ref_ids', [0] * seq_len), dtype=torch.long))
            gene_aa_alt_ids.append(torch.tensor(segment.get('aa_alt_ids', [0] * seq_len), dtype=torch.long))
            gene_event_type_ids.append(torch.tensor(segment.get('event_type_ids', [0] * seq_len), dtype=torch.long))
            gene_nt_signature_ids.append(torch.tensor(segment.get('nt_signature_ids', [0] * seq_len), dtype=torch.long))
            gene_af_values.append(torch.tensor(segment.get('af_values', [0.0] * seq_len), dtype=torch.float))
            gene_af_missing.append(torch.tensor(segment.get('af_missing', [1.0] * seq_len), dtype=torch.float))
            gene_tag_ids.append(torch.tensor(segment.get('gene_tag_ids', [0] * seq_len), dtype=torch.long))
            gene_names.append(segment.get('gene_name'))
        
        # Gene mutation bitmap, computed from the original gene_segments so it also works in flat mode
        original_genes = strain_data.get('gene_segments', [])
        gene_mutation_bitmap = torch.zeros(len(original_genes), dtype=torch.float)
        for i, seg in enumerate(original_genes):
            if int(seg.get('mutation_count', 0)) > 0:
                gene_mutation_bitmap[i] = 1.0

        lineage_raw = strain_data.get('lineage_id', -1)
        if lineage_raw is None or lineage_raw < 0:
            lineage_raw = self.unknown_lineage_idx
        return {
            'gene_input_ids': gene_input_ids,  # List of tensors
            'gene_attention_masks': gene_attention_masks,  # List of tensors
            'gene_position_ids': gene_position_ids,
            'gene_weights': gene_weights,
                'gene_aa_ref_ids': gene_aa_ref_ids,
                'gene_aa_alt_ids': gene_aa_alt_ids,
                'gene_event_type_ids': gene_event_type_ids,
                'gene_nt_signature_ids': gene_nt_signature_ids,
                'gene_af_values': gene_af_values,
                'gene_af_missing': gene_af_missing,
            'gene_tag_ids': gene_tag_ids,
            'gene_names': gene_names,
            'strain_id': strain_data.get('strain_id'),
            'label': torch.tensor(float(strain_data['label']), dtype=torch.float),
            'label_bin': torch.tensor(int(strain_data.get('label_bin', 0)), dtype=torch.long),
            'num_genes': len(strain_data[segments_key]),
            'lineage_id': torch.tensor(int(lineage_raw), dtype=torch.long),
            'lof_label': torch.tensor(int(strain_data.get('lof_label', 0)), dtype=torch.long),
            'gene_disruption_label': torch.tensor(int(strain_data.get('gene_disruption_label', 0)), dtype=torch.long),
            'pattern_type_label': torch.tensor(int(strain_data.get('pattern_type_label', 0)), dtype=torch.long),
            'gene_mutation_bitmap': gene_mutation_bitmap,  # [G] gene mutation bitmap
            'gene_disruption_score': torch.tensor(float(strain_data.get('gene_disruption_score', 0.0)), dtype=torch.float),
            'mic_available': torch.tensor(float(strain_data.get('mic_available', False)), dtype=torch.float),
            'mic_log2': torch.tensor(float(strain_data.get('mic_log2', float('nan'))), dtype=torch.float),
        }

class AbsoluteGenomicPositionEncoding(torch.nn.Module):
    """Sinusoidal position embedding based on event anchor positions."""

    def __init__(self, hidden_size: int, genome_length: int = GENOME_LENGTH, max_timescale: float = 1e4):
        super().__init__()
        self.hidden_size = int(hidden_size)
        self.genome_length = float(genome_length) if genome_length and genome_length > 0 else None
        even_dims = torch.arange(0, hidden_size, 2, dtype=torch.float)
        inv_freq = torch.exp(-math.log(max_timescale) * even_dims / max(hidden_size, 1))
        self.register_buffer('inv_freq', inv_freq, persistent=False)

    def forward(self, position_ids: torch.Tensor) -> torch.Tensor:
        positions = position_ids.to(dtype=torch.float)
        if self.genome_length is not None:
            positions = positions / self.genome_length
        sinusoid_inp = (2.0 * math.pi) * positions.unsqueeze(-1) * self.inv_freq
        embeddings = torch.zeros(*position_ids.shape, self.hidden_size, device=position_ids.device, dtype=torch.float)
        embeddings[..., 0::2] = torch.sin(sinusoid_inp)
        if self.hidden_size % 2 == 0:
            embeddings[..., 1::2] = torch.cos(sinusoid_inp)
        else:
            embeddings[..., 1::2] = torch.cos(sinusoid_inp[..., :embeddings[..., 1::2].shape[-1]])
        special_mask = (position_ids == SPECIAL_POSITION_ID).unsqueeze(-1)
        embeddings = embeddings.masked_fill(special_mask, 0.0)
        return embeddings

class RBFGenomicPositionEncoding(torch.nn.Module):
    """Radial basis function (RBF) genomic position encoding.

    Maps each position to a vector of Gaussian responses over M anchors,
    so nearby positions receive similar encodings and positional proximity is modelled explicitly.

    Two modes are supported:
    - absolute: anchors span [0, genome_length], for coarse genome-wide encoding
    - gene_relative: anchors span [GENE_REL_MIN, GENE_REL_MAX], for fine-grained within-gene encoding

    Args:
        num_anchors: number of anchors
        genome_length: upper bound of the position range (absolute mode)
        sigma: Gaussian bandwidth
        mode: 'absolute' or 'gene_relative'
    """

    def __init__(self, num_anchors: int = 64, genome_length: int = GENOME_LENGTH,
                 sigma: Optional[float] = None, mode: str = 'absolute'):
        super().__init__()
        self.num_anchors = int(num_anchors)
        self.mode = mode

        if mode == 'gene_relative':
            self.pos_min = float(GENE_REL_MIN)
            self.pos_max = float(GENE_REL_MAX)
            self.genome_length = float(GENE_REL_RANGE)
        else:
            self.pos_min = 0.0
            self.pos_max = float(genome_length)
            self.genome_length = float(genome_length)

        anchors = torch.linspace(self.pos_min, self.pos_max, self.num_anchors)
        self.register_buffer('anchors', anchors, persistent=False)

        if sigma is None:
            sigma = self.genome_length / (2.0 * self.num_anchors)
        self.sigma = float(sigma)
        self.register_buffer('inv_2sigma2', torch.tensor(-0.5 / (self.sigma ** 2)), persistent=False)

    def forward(self, position_ids: torch.Tensor) -> torch.Tensor:
        positions = position_ids.to(dtype=torch.float)
        diff = positions.unsqueeze(-1) - self.anchors
        rbf = torch.exp(self.inv_2sigma2 * (diff ** 2))

        special_mask = (position_ids == SPECIAL_POSITION_ID).unsqueeze(-1)
        rbf = rbf.masked_fill(special_mask, 0.0)
        return rbf

class LightweightGeneEncoder(torch.nn.Module):
    """Lightweight Transformer encoder for gene segments."""
    def __init__(self, vocab_size, hidden_size=256, num_layers=4, num_heads=4, max_length=2560, dropout=0.2):
        super().__init__()
        self.hidden_size = hidden_size
        self.num_layers = int(num_layers)
        self.num_heads = int(num_heads)
        self.embeddings = torch.nn.Embedding(vocab_size, hidden_size, padding_idx=EVENT_TOKEN_VOCAB['PAD'])
        self.absolute_position_encoder = AbsoluteGenomicPositionEncoding(hidden_size)
        
        # Standard TransformerEncoderLayer; forward() may need to hook into it
        encoder_layer = torch.nn.TransformerEncoderLayer(
            d_model=hidden_size,
            nhead=num_heads,
            dim_feedforward=hidden_size * 4,
            dropout=dropout,
            batch_first=True,
            norm_first=True
        )
        self.encoder = torch.nn.TransformerEncoder(encoder_layer, num_layers=num_layers)
        self.dropout = torch.nn.Dropout(dropout)
        self.attention_weights = []  # Stores attention weights (analysis mode only)
        
    def forward(
        self,
        input_ids,
        attention_mask,
        position_ids: Optional[torch.Tensor] = None,
        extra_token_embeddings: Optional[torch.Tensor] = None,
        output_attentions=False,
        return_sequence: bool = False,
    ):
        if position_ids is None:
            seq_length = input_ids.size(1)
            position_ids = torch.arange(seq_length, device=input_ids.device).unsqueeze(0)
        position_embeddings = self.absolute_position_encoder(position_ids)
        
        embeddings = self.embeddings(input_ids) + position_embeddings
        if extra_token_embeddings is not None:
            embeddings = embeddings + extra_token_embeddings
        embeddings = self.dropout(embeddings)
        
        # Padding mask: True marks positions to be masked
        padding_mask = (attention_mask == 0)
        
        if output_attentions:
            # Iterate the layers manually to capture attention weights
            self.attention_weights = []
            output = embeddings
            # Assumes batch_first=True
            
            for layer in self.encoder.layers:
                # 1. Self Attention block
                src = output
                if layer.norm_first:
                    src = layer.norm1(src)
                
                # call self_attn with need_weights=True
                # nn.MultiheadAttention forward: (query, key, value, key_padding_mask=..., need_weights=..., attn_mask=...)
                # batch_first=True -> inputs are (batch, seq, dim)
                src2, attn = layer.self_attn(src, src, src, key_padding_mask=padding_mask, need_weights=True)
                self.attention_weights.append(attn)
                
                src = src + layer.dropout1(src2)
                if not layer.norm_first:
                    src = layer.norm1(src)
                
                # 2. Feed Forward block
                src2 = src
                if layer.norm_first:
                    src2 = layer.norm2(src2)
                src2 = layer.linear2(layer.dropout(layer.activation(layer.linear1(src2))))
                src = src + layer.dropout2(src2)
                if not layer.norm_first:
                    src = layer.norm2(src)
                
                output = src
            
            if return_sequence:
                return output
            return output[:, 0, :]

        # Standard fast path through the encoder
        encoded = self.encoder(embeddings, src_key_padding_mask=padding_mask)
        
        if return_sequence:
            return encoded
        # Return the CLS representation (CLS is assumed to be at position 0)
        return encoded[:, 0, :]  # [batch_size, hidden_size]

class GeneSegmentDrugResistanceModel(torch.nn.Module):
    """Gene-segment drug-resistance prediction model (streamlined: flat-only, no MoE or inter-gene attention)."""
    def __init__(self, token_vocab_size, aa_ref_vocab_size, aa_alt_vocab_size, event_type_vocab_size,
                 nt_signature_vocab_size, aa_ref_pad_idx=0, aa_alt_pad_idx=0, event_type_pad_idx=0,
                 nt_signature_pad_idx=0, gene_tag_vocab_size: int = 256, gene_encoder_type='lightweight',
                 num_labels=2, dropout=0.2,
                 num_lineages=0,
                 num_gene_pool_heads: int = 4,
                 hidden_size: int = 256,
                 legacy_component_fusion: bool = False,
                 gene_encoder_num_layers: int = 4,
                 gene_encoder_num_heads: int = 8,
                 rbf_num_anchors: int = GENE_REL_ANCHORS,
                 rbf_sigma: float = 25.0,
                 lineage_embed_dim: int = 32):
        super().__init__()

        self.gene_encoder_type = 'lightweight'
        self.num_lineages = num_lineages
        self.num_gene_pool_heads = max(1, int(num_gene_pool_heads))
        self.event_token_id = ALL_EVENT_TOKEN_IDS
        self.legacy_component_fusion = bool(legacy_component_fusion)
        
        hidden_size = int(hidden_size)
        self.hidden_size = hidden_size
        self.gene_encoder = LightweightGeneEncoder(
            token_vocab_size,
            hidden_size=hidden_size,
            num_layers=gene_encoder_num_layers,
            num_heads=gene_encoder_num_heads,
            dropout=dropout,
        )

        nt_signature_embed_dim = max(32, hidden_size // 4)
        self.aa_ref_embedding = torch.nn.Embedding(aa_ref_vocab_size, hidden_size, padding_idx=aa_ref_pad_idx)
        self.aa_alt_embedding = torch.nn.Embedding(aa_alt_vocab_size, hidden_size, padding_idx=aa_alt_pad_idx)
        self.event_type_embedding = torch.nn.Embedding(event_type_vocab_size, hidden_size, padding_idx=event_type_pad_idx)

        # Physicochemical AA initialisation (overrides the random initial weights)
        if aa_ref_vocab_size > 20:
            try:
                # The feature_vocabs vocabularies are not available inside the module; initialisation happens in train_model when needed
                pass
            except Exception:
                pass
        self.nt_signature_embedding = torch.nn.Embedding(
            nt_signature_vocab_size, nt_signature_embed_dim, padding_idx=nt_signature_pad_idx,
        )
        self.nt_signature_slot_embedding = torch.nn.Embedding(3, nt_signature_embed_dim)
        self.gene_tag_embedding = torch.nn.Embedding(max(2, int(gene_tag_vocab_size)), hidden_size, padding_idx=0)
        self.nt_signature_projection = torch.nn.Linear(nt_signature_embed_dim, hidden_size, bias=False)
        content_dim = hidden_size * 4
        location_dim = hidden_size * 2
        fusion_dim = hidden_size * 2
        self.content_fuse = torch.nn.Sequential(
            torch.nn.LayerNorm(content_dim),
            torch.nn.Linear(content_dim, hidden_size),
            torch.nn.GELU(),
        )
        self.location_fuse = torch.nn.Sequential(
            torch.nn.LayerNorm(location_dim),
            torch.nn.Linear(location_dim, hidden_size),
            torch.nn.GELU(),
        )
        self.component_fuse = torch.nn.Sequential(
            torch.nn.LayerNorm(fusion_dim),
            torch.nn.Linear(fusion_dim, hidden_size),
            torch.nn.GELU(),
        )
        self.absolute_position_encoder = AbsoluteGenomicPositionEncoding(hidden_size)
        self.rbf_position_encoder = RBFGenomicPositionEncoding(
            num_anchors=rbf_num_anchors, mode='gene_relative', sigma=rbf_sigma,
        )
        self.rbf_anchor_embeddings = torch.nn.Embedding(rbf_num_anchors, hidden_size)  # One learnable embedding per anchor
        self.rbf_scale = torch.nn.Parameter(torch.tensor(0.0))  # Learnable scale factor

        # Mutation-level multi-head attention pooling; weights can later be aggregated by gene_tag into gene-level importance.
        self.gene_pool_key = torch.nn.Linear(hidden_size, hidden_size)
        self.gene_pool_value = torch.nn.Linear(hidden_size, hidden_size)
        self.gene_pool_queries = torch.nn.Parameter(torch.randn(self.num_gene_pool_heads, hidden_size) * 0.02)
        self.gene_pool_output = torch.nn.Sequential(
            torch.nn.Linear(hidden_size * self.num_gene_pool_heads, hidden_size),
            torch.nn.GELU(),
            torch.nn.Dropout(dropout),
        )

        # Component skip: shortcut gradient path that bypasses the Transformer
        self.comp_skip_proj = torch.nn.Linear(hidden_size, hidden_size, bias=False)

        # Classifier takes a single hidden_size input (interaction_delta is no longer concatenated)
        classifier_hidden_dim = max(hidden_size // 2, 64)
        self.classifier = torch.nn.Sequential(
            torch.nn.Dropout(dropout),
            torch.nn.Linear(hidden_size, classifier_hidden_dim),
            torch.nn.ReLU(),
            torch.nn.Dropout(dropout),
            torch.nn.Linear(classifier_hidden_dim, num_labels),
        )

        # Aux heads
        aux_hidden_dim = max(classifier_hidden_dim // 2, 32)
        self.gene_disruption_head = torch.nn.Sequential(
            torch.nn.Dropout(dropout),
            torch.nn.Linear(hidden_size, aux_hidden_dim),
            torch.nn.GELU(),
            torch.nn.Dropout(dropout),
            torch.nn.Linear(aux_hidden_dim, 1),  # Single continuous regression target
        )
        self.simple_lineage_head = torch.nn.Linear(hidden_size, max(1, num_lineages))

        # SupCon projection head
        self.contrastive_proj = torch.nn.Sequential(
            torch.nn.Linear(hidden_size, hidden_size),
            torch.nn.ReLU(),
            torch.nn.Dropout(dropout),
            torch.nn.Linear(hidden_size, 128),
        )

        # MIC regression head
        mic_hidden = max(hidden_size // 2, 64)
        self.mic_head = torch.nn.Sequential(
            torch.nn.Dropout(dropout),
            torch.nn.Linear(hidden_size, mic_hidden),
            torch.nn.GELU(),
            torch.nn.Dropout(dropout),
            torch.nn.Linear(mic_hidden, 1),
        )

        # FiLM: lineage modulates the mutation representation (no concatenation)
        # "Read this mutation this way on a lineage X background"
        self.lineage_embedding = torch.nn.Embedding(max(1, num_lineages), lineage_embed_dim)
        self.film_gamma = torch.nn.Linear(lineage_embed_dim, hidden_size)  # Modulation scale
        self.film_beta = torch.nn.Linear(lineage_embed_dim, hidden_size)   # Modulation shift
        # The lineage aux head is retained for auxiliary supervision

    def set_feature_extractor_trainable(self, trainable: bool) -> None:
        modules = [
            self.gene_encoder,
            self.aa_ref_embedding, self.aa_alt_embedding,
            self.event_type_embedding, self.nt_signature_embedding, self.nt_signature_slot_embedding,
            self.nt_signature_projection, self.content_fuse, self.location_fuse,
            self.component_fuse, self.absolute_position_encoder,
            self.gene_pool_key, self.gene_pool_value, self.gene_pool_output,
        ]
        for module in modules:
            if module is not None:
                for param in module.parameters():
                    param.requires_grad = bool(trainable)
        for param in (self.gene_pool_queries,):
            if param is not None:
                param.requires_grad = bool(trainable)
        for p in self.comp_skip_proj.parameters():
            p.requires_grad = bool(trainable)
        for p in self.mic_head.parameters():
            p.requires_grad = bool(trainable)
        for p in self.lineage_embedding.parameters():
            p.requires_grad = bool(trainable)
        for p in self.film_gamma.parameters():
            p.requires_grad = bool(trainable)
        for p in self.film_beta.parameters():
            p.requires_grad = bool(trainable)
        for p in self.rbf_anchor_embeddings.parameters():
            p.requires_grad = bool(trainable)
        self.rbf_scale.requires_grad = bool(trainable)

    def set_all_trainable(self) -> None:
        """Set all parameters trainable (single-stage training)."""
        for p in self.parameters():
            p.requires_grad = True

    def _nt_signature_component_embedding(self, nt_signature_ids: torch.Tensor) -> torch.Tensor:
        nt_ids = nt_signature_ids.to(dtype=torch.long)
        if nt_ids.dim() >= 3 and nt_ids.size(-1) == 3:
            # Three-slot representation: slot indices 0/1/2 correspond to codon positions 1/2/3.
            # The nucleotide substitution token must be bound to its codon position multiplicatively.
            # Otherwise (slot_embeds + pos_embeds).sum() is separable
            # (Σ token_i + Σ pos_i): the token sum is order-independent and the pos sum is constant,
            # so the same substitution at codon position 1, 2 or 3 gets an identical embedding and codon-position information cancels out.
            # With token ⊙ (1 + pos), PAD tokens embed to 0 (padding_idx)
            # and drop out of the sum; Σ token_i ⊙ (1 + pos_i) contains the cross term Σ token_i⊙pos_i,
            # which binds each substitution to its codon position, so the positions are distinguishable.
            slot_embeds = self.nt_signature_embedding(nt_ids)
            slot_positions = torch.arange(3, device=nt_ids.device, dtype=torch.long)
            pos_embeds = self.nt_signature_slot_embedding(slot_positions)
            nt_embeds = (slot_embeds * (1.0 + pos_embeds)).sum(dim=-2)
        else:
            nt_embeds = self.nt_signature_embedding(nt_ids)
        return self.nt_signature_projection(nt_embeds)

    def _compose_legacy_component_embeddings(
        self,
        aa_ref_ids: torch.Tensor,
        aa_alt_ids: torch.Tensor,
        event_type_ids: torch.Tensor,
        nt_signature_ids: torch.Tensor,
        gene_tag_ids: torch.Tensor,
    ) -> torch.Tensor:
        aa_ref_embeds = self.aa_ref_embedding(aa_ref_ids)
        aa_alt_embeds = self.aa_alt_embedding(aa_alt_ids)
        event_type_embeds = self.event_type_embedding(event_type_ids)
        nt_signature_embeds = self._nt_signature_component_embedding(nt_signature_ids)
        gene_tag_embeds = self.gene_tag_embedding(gene_tag_ids)
        return aa_ref_embeds + aa_alt_embeds + event_type_embeds + nt_signature_embeds + gene_tag_embeds

    def init_aa_embeddings(
        self,
        aa_ref_vocab: Dict[str, int],
        aa_alt_vocab: Dict[str, int],
        aa_init: str = 'physical',
        esm2_path: Optional[str] = None,
    ) -> None:
        """Initialise the AA embedding weights."""
        hidden_size = self.aa_ref_embedding.weight.shape[1]
        strategy = str(aa_init or 'physical').strip().lower()

        if strategy == 'random':
            print("[init_aa] aa_init=random; keeping random initialization")
            return

        if strategy == 'physical':
            ref_init = build_aa_property_matrix(aa_ref_vocab, hidden_size)
            alt_init = build_aa_property_matrix(aa_alt_vocab, hidden_size)
        elif strategy == 'esm2':
            esm2_payload = _load_esm2_reference_payload(local_path=esm2_path)  # raises RuntimeError directly on failure
            projection = _build_esm2_projection(int(esm2_payload['embedding_dim']), hidden_size)
            ref_init = build_aa_esm2_matrix(aa_ref_vocab, esm2_payload, projection)
            alt_init = build_aa_esm2_matrix(aa_alt_vocab, esm2_payload, projection)
        else:
            raise ValueError(f"Unsupported aa_init strategy: {aa_init}")

        if ref_init is not None and alt_init is not None:
            with torch.no_grad():
                self.aa_ref_embedding.weight.copy_(ref_init)
                self.aa_alt_embedding.weight.copy_(alt_init)
            if strategy == 'esm2':
                print(
                    f"[init_aa] ESM2({_resolve_esm2_model_name(esm2_path)}): aa_ref={len(aa_ref_vocab)} tokens, "
                    f"aa_alt={len(aa_alt_vocab)} tokens -> linear-projection initialization complete"
                )
            else:
                print(f"[init_aa] BioPython: aa_ref={len(aa_ref_vocab)} tokens, aa_alt={len(aa_alt_vocab)} tokens -> physicochemical-property initialization complete")
        else:
            raise RuntimeError(f"[init_aa] {strategy} initialization produced no embedding matrix")

    def _compose_content_embeddings(
        self,
        aa_ref_ids: torch.Tensor,
        aa_alt_ids: torch.Tensor,
        event_type_ids: torch.Tensor,
        nt_signature_ids: torch.Tensor,
    ) -> torch.Tensor:
        aa_ref_embeds = self.aa_ref_embedding(aa_ref_ids)
        aa_alt_embeds = self.aa_alt_embedding(aa_alt_ids)
        event_type_embeds = self.event_type_embedding(event_type_ids)
        nt_signature_embeds = self._nt_signature_component_embedding(nt_signature_ids)
        fused = torch.cat(
            [aa_ref_embeds, aa_alt_embeds, event_type_embeds, nt_signature_embeds],
            dim=-1,
        )
        return self.content_fuse(fused)

    def _compose_location_embeddings(
        self,
        position_ids: torch.Tensor,
        gene_tag_ids: torch.Tensor,
    ) -> torch.Tensor:
        gene_tag_embeds = self.gene_tag_embedding(gene_tag_ids)
        rbf_raw = self.rbf_position_encoder(position_ids)  # [..., L, 512]
        rbf_embeds = torch.matmul(rbf_raw, self.rbf_anchor_embeddings.weight)  # [..., L, hidden_size]
        location_fused = torch.cat(
            [gene_tag_embeds, F.softplus(self.rbf_scale) * rbf_embeds],
            dim=-1,
        )
        return self.location_fuse(location_fused)

    def _encode_gene_segment(
        self,
        input_ids: torch.Tensor,
        attention_mask: torch.Tensor,
        position_ids: Optional[torch.Tensor],
        aa_ref_ids: torch.Tensor,
        aa_alt_ids: torch.Tensor,
        event_type_ids: torch.Tensor,
        nt_signature_ids: torch.Tensor,
        gene_tag_ids: torch.Tensor,
        af_values: Optional[torch.Tensor] = None,
        af_missing: Optional[torch.Tensor] = None,
        return_attention: bool = False,
    ) -> Tuple[torch.Tensor, Optional[List[torch.Tensor]], Optional[torch.Tensor], Optional[torch.Tensor], Optional[torch.Tensor], Optional[torch.Tensor]]:
        input_ids = input_ids.unsqueeze(0)
        attention_mask = attention_mask.unsqueeze(0)
        if position_ids is None:
            position_ids = torch.zeros_like(input_ids)
        else:
            position_ids = position_ids.unsqueeze(0).to(input_ids.device)

        aa_ref_ids = aa_ref_ids.unsqueeze(0).to(input_ids.device)
        aa_alt_ids = aa_alt_ids.unsqueeze(0).to(input_ids.device)
        event_type_ids = event_type_ids.unsqueeze(0).to(input_ids.device)
        nt_signature_ids = nt_signature_ids.unsqueeze(0).to(input_ids.device)
        gene_tag_ids = gene_tag_ids.unsqueeze(0).to(input_ids.device)
        if af_values is not None:
            af_values = af_values.unsqueeze(0).to(input_ids.device)
        if af_missing is not None:
            af_missing = af_missing.unsqueeze(0).to(input_ids.device)
        if self.legacy_component_fusion:
            component_embeds = self._compose_legacy_component_embeddings(
                aa_ref_ids, aa_alt_ids, event_type_ids, nt_signature_ids, gene_tag_ids,
            )
            rbf_raw = self.rbf_position_encoder(position_ids)  # [..., L, 512]
            rbf_embeds = torch.matmul(rbf_raw, self.rbf_anchor_embeddings.weight)  # [..., L, hidden_size]
            component_embeds = component_embeds + F.softplus(self.rbf_scale) * rbf_embeds
        else:
            content_embeds = self._compose_content_embeddings(
                aa_ref_ids, aa_alt_ids, event_type_ids, nt_signature_ids,
            )
            location_embeds = self._compose_location_embeddings(
                position_ids, gene_tag_ids,
            )
            component_embeds = self.component_fuse(torch.cat([content_embeds, location_embeds], dim=-1))

        attn_stack: Optional[List[torch.Tensor]] = None
        mutation_vectors: Optional[torch.Tensor] = None
        token_repr = self.gene_encoder(
            input_ids, attention_mask,
            position_ids=position_ids,
            extra_token_embeddings=component_embeds,
            output_attentions=return_attention,
            return_sequence=True,
        )
        gene_repr = token_repr[:, 0, :]
        if return_attention and getattr(self.gene_encoder, 'attention_weights', None):
            attn_stack = [att.detach().cpu() for att in self.gene_encoder.attention_weights]

        event_mask = (
            (attention_mask > 0)
            & (input_ids != EVENT_TOKEN_VOCAB['PAD'])
            & (input_ids != EVENT_TOKEN_VOCAB['CLS'])
            & (input_ids != EVENT_TOKEN_VOCAB['EOS'])
            & (input_ids != EVENT_TOKEN_VOCAB['WT'])
        )
        if torch.any(event_mask):
            mutation_vectors = token_repr[event_mask]
            event_token_ids = input_ids[event_mask]
            event_gene_tag_ids = gene_tag_ids[event_mask]
        else:
            event_token_ids = None
            event_gene_tag_ids = None

        valid_mask = (attention_mask > 0).unsqueeze(-1).to(dtype=component_embeds.dtype)
        comp_summary = (component_embeds * valid_mask).sum(dim=1) / valid_mask.sum(dim=1).clamp_min(1.0)
        return gene_repr.squeeze(0), attn_stack, mutation_vectors, event_token_ids, comp_summary.squeeze(0), event_gene_tag_ids

    def _attention_pool_by_batch(self, gene_representations, gene_weights, batch_tensor, batch_size):
        """Mutation-level scaled dot-product multi-head attention pooling."""
        pooled = []
        attention_scores = torch.zeros(
            gene_representations.size(0),
            self.num_gene_pool_heads,
            device=gene_representations.device,
            dtype=gene_representations.dtype,
        )

        for batch_idx in range(batch_size):
            mask = (batch_tensor == batch_idx)
            if not torch.any(mask):
                raise ValueError(f"No corresponding gene representation was found for batch index {batch_idx}")

            reps = gene_representations[mask]
            values = self.gene_pool_value(reps)
            keys = self.gene_pool_key(reps)
            logits = torch.matmul(keys, self.gene_pool_queries.t()) / math.sqrt(keys.size(-1))
            if gene_weights is not None:
                logits = logits + torch.log(gene_weights[mask].unsqueeze(-1).clamp_min(1e-6))
            attn = F.softmax(logits.transpose(0, 1), dim=-1).transpose(0, 1)
            attention_scores[mask] = attn
            head_outputs = torch.matmul(attn.transpose(0, 1), values)
            pooled.append(self.gene_pool_output(head_outputs.reshape(-1)))

        pooled = torch.stack(pooled, dim=0)
        gene_importance = attention_scores.mean(dim=-1)
        return pooled, gene_importance

    def _encode_all_genes(
        self,
        gene_input_ids_list,
        gene_attention_masks_list,
        gene_position_ids_list=None,
        gene_weights_list=None,
        gene_aa_ref_ids_list=None,
        gene_aa_alt_ids_list=None,
        gene_event_type_ids_list=None,
        gene_nt_signature_ids_list=None,
        gene_af_values_list=None,
        gene_af_missing_list=None,
        gene_tag_ids_list=None,
        gene_name_lists=None,
        return_attention=False,
    ) -> Dict[str, Any]:
        """Encode all gene segments and return the intermediate representations.

        Returns:
            dict containing:
                gene_representations: [total_genes, hidden_size]
                gene_weight_tensor: [total_genes]
                batch_tensor: [total_genes]
                mutation_representations: [total_mutations, hidden_size]
                mutation_batch_tensor: [total_mutations]
                mutation_weight_tensor: [total_mutations]
                per_sample_intra_gene_attns (optional): nested list of attention maps
        """
        batch_size = len(gene_input_ids_list)
        all_gene_representations = []
        all_gene_weights = []
        batch_indices = []
        all_mutation_representations = []
        mutation_batch_indices = []
        all_mutation_weights = []
        all_mutation_gene_tag_ids = []
        all_comp_summaries: List[torch.Tensor] = []  # per-gene component summaries
        comp_summary_batch_indices: List[int] = []
        per_sample_intra_gene_attns: Optional[List[List[List[torch.Tensor]]]] = [] if return_attention else None

        for batch_idx in range(batch_size):
            gene_segments = gene_input_ids_list[batch_idx]
            attention_masks = gene_attention_masks_list[batch_idx]
            position_ids_list = (
                gene_position_ids_list[batch_idx]
                if gene_position_ids_list is not None else [None] * len(gene_segments)
            )
            weights = gene_weights_list[batch_idx] if gene_weights_list is not None else [None] * len(gene_segments)
            aa_ref_ids_list = gene_aa_ref_ids_list[batch_idx] if gene_aa_ref_ids_list is not None else [torch.zeros_like(seg) for seg in gene_segments]
            aa_alt_ids_list = gene_aa_alt_ids_list[batch_idx] if gene_aa_alt_ids_list is not None else [torch.zeros_like(seg) for seg in gene_segments]
            event_type_ids_list = gene_event_type_ids_list[batch_idx] if gene_event_type_ids_list is not None else [torch.zeros_like(seg) for seg in gene_segments]
            nt_signature_ids_list = gene_nt_signature_ids_list[batch_idx] if gene_nt_signature_ids_list is not None else [torch.zeros_like(seg) for seg in gene_segments]
            af_values_list = gene_af_values_list[batch_idx] if gene_af_values_list is not None else [torch.zeros_like(seg, dtype=torch.float) for seg in gene_segments]
            af_missing_list = gene_af_missing_list[batch_idx] if gene_af_missing_list is not None else [torch.ones_like(seg, dtype=torch.float) for seg in gene_segments]
            gene_tag_ids_per_sample = gene_tag_ids_list[batch_idx] if gene_tag_ids_list is not None else [torch.zeros_like(seg) for seg in gene_segments]
            sample_intra_attns: Optional[List[List[torch.Tensor]]] = [] if return_attention else None
            sample_gene_representations: List[torch.Tensor] = []
            sample_gene_weights: List[torch.Tensor] = []
            sample_has_mutation_vectors = False

            for gene_idx, (input_ids, attention_mask, position_ids, aa_ref_ids, aa_alt_ids, event_type_ids, nt_signature_ids, af_values, af_missing, gene_tag_ids) in enumerate(
                zip(gene_segments, attention_masks, position_ids_list, aa_ref_ids_list, aa_alt_ids_list, event_type_ids_list, nt_signature_ids_list, af_values_list, af_missing_list, gene_tag_ids_per_sample)
            ):
                weight_tensor = weights[gene_idx] if weights[gene_idx] is not None else None
                representation, attn_stack, mutation_vectors, _event_token_ids, comp_summary, event_gene_tag_ids = self._encode_gene_segment(
                    input_ids,
                    attention_mask,
                    position_ids,
                    aa_ref_ids,
                    aa_alt_ids,
                    event_type_ids,
                    nt_signature_ids,
                    gene_tag_ids,
                    af_values=af_values,
                    af_missing=af_missing,
                    return_attention=return_attention,
                )

                if weight_tensor is not None:
                    weight_value = weight_tensor.to(representation.device)
                else:
                    weight_value = torch.tensor(1.0, device=representation.device, dtype=representation.dtype)

                all_gene_representations.append(representation)
                all_gene_weights.append(weight_value)
                sample_gene_representations.append(representation)
                sample_gene_weights.append(weight_value)
                batch_indices.append(batch_idx)

                if mutation_vectors is not None and mutation_vectors.numel() > 0:
                    sample_has_mutation_vectors = True
                    mut_n = int(mutation_vectors.size(0))
                    all_mutation_representations.append(mutation_vectors)
                    mutation_batch_indices.extend([batch_idx] * mut_n)
                    all_mutation_weights.append(
                        torch.full(
                            (mut_n,),
                            float(weight_value.detach().item()),
                            device=representation.device,
                            dtype=representation.dtype,
                        )
                    )
                    if event_gene_tag_ids is not None:
                        all_mutation_gene_tag_ids.append(event_gene_tag_ids.to(representation.device).view(-1))

                # Collect the per-gene component summary (shortcut gradient path that bypasses the Transformer)
                all_comp_summaries.append(comp_summary)
                comp_summary_batch_indices.append(batch_idx)

                if return_attention and sample_intra_attns is not None:
                    sample_intra_attns.append(attn_stack if attn_stack is not None else [])

            if not sample_has_mutation_vectors:
                if sample_gene_representations:
                    sample_reps = torch.stack(sample_gene_representations, dim=0)
                    sample_w = torch.stack(sample_gene_weights).to(sample_reps.device)
                    sample_w_norm = sample_w / sample_w.sum().clamp_min(1e-6)
                    fallback_vec = (sample_reps * sample_w_norm.unsqueeze(-1)).sum(dim=0, keepdim=True)
                    fallback_weight = sample_w.mean().view(1)
                else:
                    hidden_size = int(self.gene_pool_queries.size(-1))
                    fallback_vec = torch.zeros(
                        (1, hidden_size),
                        device=self.gene_pool_queries.device,
                        dtype=self.gene_pool_queries.dtype,
                    )
                    fallback_weight = torch.ones((1,), device=fallback_vec.device, dtype=fallback_vec.dtype)
                all_mutation_representations.append(fallback_vec)
                mutation_batch_indices.append(batch_idx)
                all_mutation_weights.append(
                    fallback_weight.to(device=fallback_vec.device, dtype=fallback_vec.dtype)
                )
                all_mutation_gene_tag_ids.append(torch.zeros((1,), dtype=torch.long, device=fallback_vec.device))

            if return_attention and per_sample_intra_gene_attns is not None and sample_intra_attns is not None:
                per_sample_intra_gene_attns.append(sample_intra_attns)

        if not all_gene_representations:
            raise ValueError("No gene representations found")

        gene_representations = torch.stack(all_gene_representations)
        gene_weight_tensor = torch.stack(all_gene_weights).to(gene_representations.device)
        batch_tensor = torch.tensor(batch_indices, dtype=torch.long, device=gene_representations.device)

        if all_mutation_representations:
            mutation_representations = torch.cat(all_mutation_representations, dim=0)
            mutation_batch_tensor = torch.tensor(
                mutation_batch_indices,
                dtype=torch.long,
                device=gene_representations.device,
            )
            mutation_weight_tensor = torch.cat(all_mutation_weights, dim=0).to(gene_representations.device)
            mutation_gene_tag_tensor = torch.cat(all_mutation_gene_tag_ids, dim=0).to(gene_representations.device)
        else:
            mutation_representations = gene_representations
            mutation_batch_tensor = batch_tensor
            mutation_weight_tensor = gene_weight_tensor
            mutation_gene_tag_tensor = torch.zeros_like(batch_tensor)

        # Aggregate per-gene component summaries to per-sample (weighted mean by gene_weights)
        comp_summaries_tensor = torch.stack(all_comp_summaries)  # [total_genes, H]
        comp_cs_batch = torch.tensor(comp_summary_batch_indices, dtype=torch.long, device=comp_summaries_tensor.device)
        per_sample_comp_skip = torch.zeros(
            (batch_size, comp_summaries_tensor.size(-1)),
            device=comp_summaries_tensor.device,
            dtype=comp_summaries_tensor.dtype,
        )
        for b in range(batch_size):
            mask = (comp_cs_batch == b)
            if mask.any():
                w = gene_weight_tensor[comp_cs_batch == b]
                s = comp_summaries_tensor[comp_cs_batch == b]
                per_sample_comp_skip[b] = (s * w.unsqueeze(-1)).sum(dim=0) / w.sum().clamp_min(1e-6)

        result = {
            'gene_representations': gene_representations,
            'gene_weight_tensor': gene_weight_tensor,
            'batch_tensor': batch_tensor,
            'mutation_representations': mutation_representations,
            'mutation_batch_tensor': mutation_batch_tensor,
            'mutation_weight_tensor': mutation_weight_tensor,
            'mutation_gene_tag_tensor': mutation_gene_tag_tensor,
            'per_sample_comp_skip': per_sample_comp_skip,
        }
        if return_attention:
            result['per_sample_intra_gene_attns'] = per_sample_intra_gene_attns
        return result

    def forward(self, gene_input_ids_list, gene_attention_masks_list, gene_position_ids_list=None,
                gene_weights_list=None,
                gene_aa_ref_ids_list=None, gene_aa_alt_ids_list=None,
                gene_event_type_ids_list=None, gene_nt_signature_ids_list=None,
                gene_af_values_list=None, gene_af_missing_list=None,
                gene_tag_ids_list=None,
                return_attention=False, gene_name_lists=None,
                lineage_ids: Optional[torch.Tensor] = None):
        batch_size = len(gene_input_ids_list)

        encoded = self._encode_all_genes(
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
            gene_name_lists=gene_name_lists,
            return_attention=return_attention,
        )

        mutation_representations = encoded['mutation_representations']
        mutation_weight_tensor = encoded['mutation_weight_tensor']
        mutation_batch_tensor = encoded['mutation_batch_tensor']
        mutation_gene_tag_tensor = encoded['mutation_gene_tag_tensor']

        fused, gene_importance = self._attention_pool_by_batch(
            mutation_representations, mutation_weight_tensor, mutation_batch_tensor, batch_size,
        )

        # Component skip
        per_sample_comp_skip = encoded.get('per_sample_comp_skip')
        if per_sample_comp_skip is not None:
            fused = fused + self.comp_skip_proj(per_sample_comp_skip)

        # FiLM: lineage modulates the mutation representation instead of being concatenated
        if lineage_ids is not None and hasattr(self, 'lineage_embedding'):
            lineage_emb = self.lineage_embedding(lineage_ids)  # [B, 8]
            gamma = self.film_gamma(lineage_emb)               # [B, 512]
            beta = self.film_beta(lineage_emb)                 # [B, 512]
            fused = gamma * fused + beta

        logits = self.classifier(fused)
        aux = {
            'gene_disruption_pred': self.gene_disruption_head(fused).squeeze(-1),
            'simple_lineage_logits': self.simple_lineage_head(fused),
            'simple_fused_repr': fused,
            'mic_pred': self.mic_head(fused).squeeze(-1),
        }

        if return_attention:
            per_sample_mutation_attns = []
            per_sample_gene_attns = []
            for b in range(batch_size):
                mask = (mutation_batch_tensor == b)
                mutation_scores = gene_importance[mask]
                mutation_tags = mutation_gene_tag_tensor[mask]
                per_sample_mutation_attns.append(mutation_scores.detach().cpu())
                gene_scores: Dict[int, torch.Tensor] = {}
                for tag_id in torch.unique(mutation_tags):
                    tag_int = int(tag_id.detach().item())
                    if tag_int <= 0:
                        continue
                    gene_scores[tag_int] = mutation_scores[mutation_tags == tag_id].sum().detach().cpu()
                per_sample_gene_attns.append(gene_scores)
            return logits, {
                'mutation_attentions': per_sample_mutation_attns,
                'gene_attentions': per_sample_gene_attns,
            }
        return logits, aux

    def get_representation(
        self,
        gene_input_ids_list,
        gene_attention_masks_list,
        gene_position_ids_list=None,
        gene_weights_list=None,
        gene_aa_ref_ids_list=None,
        gene_aa_alt_ids_list=None,
        gene_event_type_ids_list=None,
        gene_nt_signature_ids_list=None,
        gene_af_values_list=None,
        gene_af_missing_list=None,
        gene_tag_ids_list=None,
        lineage_ids=None,
    ):
        """Return the sample-level representation (with FiLM modulation)."""
        batch_size = len(gene_input_ids_list)
        encoded = self._encode_all_genes(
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
            return_attention=False,
        )
        backbone_representations = encoded['mutation_representations']
        backbone_weight_tensor = encoded['mutation_weight_tensor']
        backbone_batch_tensor = encoded['mutation_batch_tensor']
        fused, _ = self._attention_pool_by_batch(
            backbone_representations, backbone_weight_tensor, backbone_batch_tensor, batch_size,
        )
        # Apply FiLM same as forward
        if lineage_ids is not None and hasattr(self, 'lineage_embedding'):
            lineage_emb = self.lineage_embedding(lineage_ids)
            fused = self.film_gamma(lineage_emb) * fused + self.film_beta(lineage_emb)
        return fused

def collate_fn(batch):
    """Collate function for variable-length lists of gene segments."""
    gene_input_ids_list = [item['gene_input_ids'] for item in batch]
    gene_attention_masks_list = [item['gene_attention_masks'] for item in batch]
    gene_position_ids_list = [item['gene_position_ids'] for item in batch]
    gene_weights_list = [item['gene_weights'] for item in batch]
    gene_aa_ref_ids_list = [item['gene_aa_ref_ids'] for item in batch]
    gene_aa_alt_ids_list = [item['gene_aa_alt_ids'] for item in batch]
    gene_event_type_ids_list = [item['gene_event_type_ids'] for item in batch]
    gene_nt_signature_ids_list = [item['gene_nt_signature_ids'] for item in batch]
    gene_af_values_list = [item['gene_af_values'] for item in batch]
    gene_af_missing_list = [item['gene_af_missing'] for item in batch]
    gene_tag_ids_list = [item['gene_tag_ids'] for item in batch]
    gene_name_lists = [item['gene_names'] for item in batch]
    strain_ids = [item.get('strain_id') for item in batch]
    labels = torch.stack([item['label'] for item in batch])
    lineage_ids = torch.stack([item['lineage_id'] for item in batch])
    lof_labels = torch.stack([item['lof_label'] for item in batch])
    gene_disruption_labels = torch.stack([item['gene_disruption_label'] for item in batch])
    pattern_type_labels = torch.stack([item['pattern_type_label'] for item in batch])
    gene_mutation_bitmaps = torch.stack([item['gene_mutation_bitmap'] for item in batch])  # [B, G]
    gene_disruption_scores = torch.stack([item['gene_disruption_score'] for item in batch])  # [B]
    mic_available = torch.stack([item['mic_available'] for item in batch])  # [B]
    mic_log2 = torch.stack([item['mic_log2'] for item in batch])  # [B]
    return {
        'gene_input_ids_list': gene_input_ids_list,
        'gene_attention_masks_list': gene_attention_masks_list,
        'gene_position_ids_list': gene_position_ids_list,
        'gene_weights_list': gene_weights_list,
        'gene_aa_ref_ids_list': gene_aa_ref_ids_list,
        'gene_aa_alt_ids_list': gene_aa_alt_ids_list,
        'gene_event_type_ids_list': gene_event_type_ids_list,
        'gene_nt_signature_ids_list': gene_nt_signature_ids_list,
        'gene_af_values_list': gene_af_values_list,
        'gene_af_missing_list': gene_af_missing_list,
        'gene_tag_ids_list': gene_tag_ids_list,
        'gene_name_lists': gene_name_lists,
        'strain_ids': strain_ids,
        'labels': labels,
        'lineage_ids': lineage_ids,
        'lof_labels': lof_labels,
        'gene_disruption_labels': gene_disruption_labels,
        'pattern_type_labels': pattern_type_labels,
        'gene_mutation_bitmaps': gene_mutation_bitmaps,
        'gene_disruption_scores': gene_disruption_scores,
        'mic_available': mic_available,
        'mic_log2': mic_log2,
    }

def _prepare_batch_to_device(batch: Dict[str, Any], device: torch.device) -> Dict[str, Any]:
    """Move the tensors in a batch to the given device. Supports nested lists (e.g., List[List[Tensor]])."""
    def _move_to_device(x: Any) -> Any:
        if isinstance(x, torch.Tensor):
            return x.to(device, non_blocking=True)
        if isinstance(x, list):
            return [_move_to_device(v) for v in x]
        return x

    result = {}
    for key, value in batch.items():
        result[key] = _move_to_device(value)
    return result


def _resolve_esm2_model_name(esm2_path: Optional[str]) -> str:
    """Resolve the ESM-2 model identifier actually loaded.

    When --esm2_path points at a local ModelScope/HuggingFace checkout, the
    basename encodes the real model (e.g. esm2_t33_650M_UR50D); record that in
    model_config.json instead of the stale default name, so the config matches
    the checkpoint actually used for training.
    """
    if esm2_path:
        name = os.path.basename(os.path.expanduser(str(esm2_path)).rstrip('/'))
        if name:
            return f"facebook/{name}"
    return _DEFAULT_ESM2_MODEL_NAME


def _build_model_config_dict(
    model,
    *,
    aa_init: str = 'physical',
    esm2_path: Optional[str] = None,
    data_loader_config: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    """Build the model architecture config dict that predict_moe.py uses to reconstruct the model exactly."""
    import json as _json
    config: Dict[str, Any] = {
        # === Core dimensions ===
        'hidden_size': int(model.hidden_size),
        'num_labels': 2,
        'dropout': 0.1,
        'gene_encoder_type': 'lightweight',
        'legacy_component_fusion': bool(model.legacy_component_fusion),
        # === Vocabulary sizes ===
        'token_vocab_size': int(model.gene_encoder.embeddings.weight.shape[0]),
        'aa_ref_vocab_size': int(model.aa_ref_embedding.weight.shape[0]),
        'aa_alt_vocab_size': int(model.aa_alt_embedding.weight.shape[0]),
        'event_type_vocab_size': int(model.event_type_embedding.weight.shape[0]),
        'nt_signature_vocab_size': int(model.nt_signature_embedding.weight.shape[0]),
        'nt_signature_embed_dim': int(model.nt_signature_embedding.weight.shape[1]),
        'gene_tag_vocab_size': int(model.gene_tag_embedding.weight.shape[0]),
        # === padding idx ===
        'aa_ref_pad_idx': int(model.aa_ref_embedding.padding_idx),
        'aa_alt_pad_idx': int(model.aa_alt_embedding.padding_idx),
        'event_type_pad_idx': int(model.event_type_embedding.padding_idx),
        'nt_signature_pad_idx': int(model.nt_signature_embedding.padding_idx),
        # === Pooling / lineage ===
        'num_gene_pool_heads': int(model.num_gene_pool_heads),
        'num_lineages': int(model.num_lineages),
        # === AA embedding initialisation ===
        'aa_init': str(aa_init or 'physical'),
        'esm2_model': _resolve_esm2_model_name(esm2_path) if str(aa_init or 'physical').strip().lower() == 'esm2' else None,
        # === Gene encoder ===
        'gene_encoder': {
            'num_layers': int(getattr(model.gene_encoder, 'num_layers', 4)),
            'num_heads': int(getattr(model.gene_encoder, 'num_heads', 8)),
        },
        # === RBF position encoding ===
        'rbf_position_encoder': {
            'num_anchors': int(model.rbf_anchor_embeddings.weight.shape[0]),
            'sigma': 25.0,
            'mode': 'gene_relative',
            'rbf_scale': float(model.rbf_scale.detach().cpu().item()),
        },
        # === Classifier ===
        'classifier': {
            'hidden_dim': int(model.classifier[1].weight.shape[0]),
        },
        # === Contrastive projection head ===
        'contrastive_proj': {
            'proj_dim': int(model.contrastive_proj[-1].weight.shape[0]),
        },
        # === FiLM lineage modulation ===
        'film': {
            'lineage_embed_dim': int(model.lineage_embedding.weight.shape[1]),
            'lineage_vocab_size': int(model.lineage_embedding.weight.shape[0]),
        },
        # === Auxiliary heads ===
        'gene_disruption_head': {
            'hidden_dim': int(model.gene_disruption_head[1].weight.shape[0]),
        },
        'mic_head': {
            'hidden_dim': int(model.mic_head[1].weight.shape[0]),
        },
    }
    if data_loader_config is not None:
        config['data_loader'] = dict(data_loader_config)
    return config

def _save_model_config_json(config: Dict[str, Any], root_dir: Path) -> None:
    import json as _json
    root_dir.mkdir(parents=True, exist_ok=True)
    config_path = root_dir / 'model_config.json'
    with open(config_path, 'w') as f:
        _json.dump(config, f, indent=2, ensure_ascii=False)
    print(f"[config] Model architecture config saved to {config_path}")

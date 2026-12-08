#!/usr/bin/env python3
"""Model analysis entrypoint for trained DR experiments.

This script loads a finished experiment directory, restores the trained
GeneSegmentDrugResistanceModel, and generates drug-specific interpretability
tables using ablation-based scoring.

Outputs are written under:
  <experiment_dir>/analysis/<drug>/<dataset>_<split>/

Produced tables:
  - mutation_importance_per_strain.csv
  - mutation_importance.csv
  - gene_importance_per_strain.csv
  - gene_importance.csv
  - gene_interaction_per_strain.csv (optional)
  - gene_interaction.csv (optional)

Notes:
  - Mutation and gene importance are computed by masking the corresponding
    tokens in the flat mutation sequence and measuring probability change.
  - Gene interactions, if enabled, are an approximate second-order ablation
    score. The architecture has no explicit gene-gene interaction layer.
"""

from __future__ import annotations

import argparse
import copy
import importlib.util
import json
import os
import re
import sys
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader

_PACKAGE_ROOT = Path(__file__).resolve().parents[2]
for _code_subdir in (_PACKAGE_ROOT / "code" / "tbmutformer", _PACKAGE_ROOT / "code" / "analysis"):
    if str(_code_subdir) not in sys.path:
        sys.path.insert(0, str(_code_subdir))

from config import resolve_device, slugify, read_phenotype_csv
from data import load_processed_feature_vocabs, resolve_drug_abbreviations
from model import GeneSegmentDataset, GeneSegmentDrugResistanceModel, collate_fn
from train import _prepare_batch_to_device
from annotation_utils import local_hgvs_label_for_event, resolve_display_gene_for_event


DEFAULT_DATA_ROOT = _PACKAGE_ROOT / "data"
DATASET_TAGS: Tuple[str, ...] = ("final", "sz")
_TX_INDEX_CACHE: Optional[Any] = None
_GENOME_SEQ_CACHE: Optional[str] = None
_TRANSCRIPT_MAPPING_CACHE: Optional[Any] = None
_VCF_PREPROC_CACHE: Optional[Any] = None


def _normalize_text(value: Any) -> str:
    text = str(value or "").strip()
    if text.lower() in {"nan", "none", "null"}:
        return ""
    return text


def _sanitize_site_label(label: Any, gene_name: Any = None) -> str:
    """Normalize site labels for downstream tables.

    The model/data pipeline may emit synonymous labels such as 'gid:p.='.
    Those are legal in HGVS-like context but inconvenient for summary tables
    and downstream joins, so we convert them to a stable 'p.Syn' form.
    """
    text = _normalize_text(label)
    if not text:
        return text
    text = text.replace(":p.=", ":p.Syn")
    text = text.replace(" p.=", " p.Syn")
    text = text.replace("p.=", "p.Syn")
    if gene_name:
        gene_text = _normalize_text(gene_name)
        if gene_text and ":" not in text:
            text = f"{gene_text}:{text}"
    return text


def _load_dr_modules() -> Tuple[Any, Any]:
    global _TRANSCRIPT_MAPPING_CACHE, _VCF_PREPROC_CACHE
    if _TRANSCRIPT_MAPPING_CACHE is not None and _VCF_PREPROC_CACHE is not None:
        return _TRANSCRIPT_MAPPING_CACHE, _VCF_PREPROC_CACHE

    # Modules live next to this file (scripts/). They were previously looked up
    # under DEFAULT_DATA_ROOT (data/), which does not contain them — that silently
    # disabled precise c. HGVS annotation. No silent fallback: fail loudly.
    script_dir = Path(__file__).resolve().parent
    tm_path = script_dir / "transcript_mapping.py"
    vcf_path = script_dir / "vcf_to_final_processed_input.py"
    if not tm_path.is_file() or not vcf_path.is_file():
        raise FileNotFoundError(
            f"DR annotation modules not found: {tm_path} / {vcf_path}. "
            "Precise c. HGVS resolution would be silently disabled — fix the loader or the modules."
        )

    try:
        dr_root = str(script_dir)
        if dr_root not in sys.path:
            sys.path.insert(0, dr_root)

        tm_spec = importlib.util.spec_from_file_location("dr_transcript_mapping", tm_path)
        if tm_spec is None or tm_spec.loader is None:
            raise RuntimeError(f"cannot build module spec for {tm_path}")
        tm_mod = importlib.util.module_from_spec(tm_spec)
        sys.modules[tm_spec.name] = tm_mod
        tm_spec.loader.exec_module(tm_mod)

        vcf_spec = importlib.util.spec_from_file_location("dr_vcf_preproc", vcf_path)
        if vcf_spec is None or vcf_spec.loader is None:
            raise RuntimeError(f"cannot build module spec for {vcf_path}")
        vcf_mod = importlib.util.module_from_spec(vcf_spec)
        sys.modules[vcf_spec.name] = vcf_mod
        vcf_spec.loader.exec_module(vcf_mod)

        _TRANSCRIPT_MAPPING_CACHE = tm_mod
        _VCF_PREPROC_CACHE = vcf_mod
        return tm_mod, vcf_mod
    except Exception as exc:
        _TRANSCRIPT_MAPPING_CACHE = None
        _VCF_PREPROC_CACHE = None
        raise RuntimeError(f"failed to load DR annotation modules ({tm_path}, {vcf_path}): {exc}") from exc


def _load_transcript_resources() -> Tuple[Any, str]:
    global _TX_INDEX_CACHE, _GENOME_SEQ_CACHE
    if _TX_INDEX_CACHE is not None and _GENOME_SEQ_CACHE is not None:
        return _TX_INDEX_CACHE, _GENOME_SEQ_CACHE
    tm_mod, vcf_mod = _load_dr_modules()
    gff_path = DEFAULT_DATA_ROOT / "reference" / "genomic.gff"
    fasta_path = DEFAULT_DATA_ROOT / "reference" / "sequence.fasta"
    if not gff_path.is_file() or not fasta_path.is_file():
        raise FileNotFoundError(
            f"transcript resources not found: {gff_path} / {fasta_path}. "
            "Precise c. HGVS resolution would be silently disabled — no silent fallback."
        )
    try:
        _TX_INDEX_CACHE = tm_mod.build_tx_index(gff_path=gff_path, seqid=vcf_mod.SEQID)
        _GENOME_SEQ_CACHE = vcf_mod.load_reference_sequence(fasta_path)
    except Exception as exc:
        _TX_INDEX_CACHE = None
        _GENOME_SEQ_CACHE = None
        raise RuntimeError(f"failed to build transcript index / load reference sequence: {exc}") from exc
    return _TX_INDEX_CACHE, _GENOME_SEQ_CACHE


def _resolve_precise_site_label(
    *,
    event: Dict[str, Any],
    gene_name: str,
    site_label: str,
    mutation_label: str,
) -> str:
    """Upgrade vague synonymous labels such as gene:p.= / gene:p.Syn to exact c. HGVS.

    This uses genome_position + nt signature when available and falls back to the
    original label on any failure.
    """
    label_text = _normalize_text(site_label)
    is_syn = bool(event.get("is_synonymous", False)) or ("p.Syn" in label_text) or label_text.endswith("p.=")
    if not is_syn:
        return site_label
    if ":c." in label_text or label_text.startswith("c.") or ":n." in label_text or label_text.startswith("n."):
        return site_label

    genome_position = event.get("genome_position")
    nt_sig = _normalize_text(event.get("nt_signature_token") or mutation_label)
    if genome_position is None or not re.fullmatch(r"[ACGT]2[ACGT]", nt_sig):
        return site_label

    ref_base, alt_base = nt_sig.split("2", 1)
    tx_index, genome_seq = _load_transcript_resources()
    tm_mod, vcf_mod = _load_dr_modules()
    try:
        pos = int(genome_position)
        tx, hgvs_c, _hgvs_p = tm_mod.annotate_variant_cp(
            tx_index=tx_index,
            genome_seq=genome_seq,
            seqid=vcf_mod.SEQID,
            genegrid=gene_name,
            pos_1based=pos,
            ref=ref_base,
            alt=alt_base,
        )
        if hgvs_c:
            if not hgvs_c.startswith(f"{gene_name}:"):
                return f"{gene_name}:{hgvs_c.split(':', 1)[-1]}"
            return hgvs_c
    except Exception as exc:
        raise RuntimeError(
            f"precise HGVS resolution failed for gene={gene_name!r} site={site_label!r} "
            f"mutation={mutation_label!r} genome_position={genome_position!r}: {exc}"
        ) from exc
    return site_label


def _is_standard_mutation_format(*, site_label: str, mutation_label: str) -> bool:
    """Return True only for standard HGVS-like mutation notations.

    Accept examples:
    - gene:p.Ser315Thr / p.Ser315Thr
    - gene:c.-15C>T / c.123A>G
    - gene:n.1022_1032del...ins...

    Reject fallback notations such as:
    - C2A / G2T
    - site123
    - empty labels
    """
    s = _normalize_text(site_label)
    m = _normalize_text(mutation_label)
    if not s and not m:
        return False

    merged = " | ".join([x for x in [s, m] if x])
    # Require an HGVS-like anchor: p./c./n. somewhere in label text.
    has_hgvs_anchor = bool(re.search(r"(^|[:\s])(p\.|c\.|n\.)", merged))
    if not has_hgvs_anchor:
        return False

    # If the site label itself is already HGVS-like, keep it even when
    # mutation_label is only a raw nt-signature helper token such as C2A/G2T.
    site_has_hgvs_anchor = bool(re.search(r"(^|[:\s])(p\.|c\.|n\.)", s))
    if not site_has_hgvs_anchor:
        # Reject raw nucleotide substitution fallback token like C2A / G2T / A123T
        # only when there is no HGVS site label to disambiguate it.
        raw_token = _normalize_text(m) if m else _normalize_text(s.split(":")[-1])
        if re.fullmatch(r"[ACGT]\d+[ACGT]", raw_token):
            return False

    # Reject generic site fallback.
    if re.fullmatch(r"site\d+", _normalize_text(s), flags=re.IGNORECASE):
        return False

    return True


def _bootstrap_mean_ci(
    values: Sequence[float],
    *,
    alpha: float = 0.95,
    n_bootstrap: int = 1000,
    seed: int = 42,
) -> Tuple[float, float]:
    arr = np.asarray(list(values), dtype=float)
    arr = arr[np.isfinite(arr)]
    if arr.size == 0:
        return float("nan"), float("nan")
    if arr.size == 1:
        return float(arr[0]), float(arr[0])
    rng = np.random.default_rng(int(seed))
    n_boot = max(1, int(n_bootstrap))
    sample_means = np.empty(n_boot, dtype=float)
    for i in range(n_boot):
        idx = rng.integers(0, arr.size, size=arr.size)
        sample_means[i] = float(np.mean(arr[idx]))
    low_q = (1.0 - float(alpha)) / 2.0
    high_q = 1.0 - low_q
    return float(np.quantile(sample_means, low_q)), float(np.quantile(sample_means, high_q))


def _load_model_config(experiment_dir: Path) -> Optional[Dict[str, Any]]:
    cfg_path = experiment_dir / "model_config.json"
    if not cfg_path.is_file():
        return None
    try:
        with cfg_path.open("r", encoding="utf-8") as f:
            return json.load(f)
    except Exception:
        return None


def _find_model_path(experiment_dir: Path, drug: str, dataset: str, explicit_model_path: Optional[str]) -> Path:
    if explicit_model_path:
        p = Path(explicit_model_path).expanduser().resolve()
        if not p.is_file():
            raise FileNotFoundError(f"Model file does not exist: {p}")
        return p

    model_dir = experiment_dir / "model_weights"
    if not model_dir.is_dir():
        raise FileNotFoundError(f"Model directory not found: {model_dir}")

    drug_slug = slugify(drug)
    patterns = [
        f"{drug_slug}_{dataset}_*.pth",
        f"{drug_slug}_*.pth",
    ]
    candidates: List[Path] = []
    for pattern in patterns:
        candidates.extend(sorted(model_dir.glob(pattern)))
    candidates = [p for p in candidates if "_fold" not in p.stem]
    if not candidates:
        raise FileNotFoundError(f"No model file for drug {drug} was found in {model_dir}")
    uniq = sorted(set(candidates))
    if len(uniq) > 1:
        raise ValueError(
            f"ambiguous model files for {drug}: {len(uniq)} candidates ({[str(p) for p in uniq]}). "
            "No silent 'latest checkpoint' pick — pass --model_path explicitly."
        )
    return uniq[0]


def _find_analysis_data_path(
    experiment_dir: Path,
    drug: str,
    dataset: str,
    explicit_analysis_data_path: Optional[str],
    model_path: Optional[Path] = None,
) -> Path:
    """Return the analysis_data payload written by the training run of model_path.

    The training run writes analysis_data/<drug>/<dataset>/analysis_data_<suffix>.pth,
    where <suffix> is the checkpoint name without the drug, dataset and timestamp
    tokens. That single path is required to exist.
    """
    if explicit_analysis_data_path:
        p = Path(explicit_analysis_data_path).expanduser().resolve()
        if not p.is_file():
            raise FileNotFoundError(f"analysis_data file does not exist: {p}")
        return p
    if model_path is None:
        raise ValueError(f"cannot locate analysis_data for {drug} without a model path; pass --analysis_data_path")

    drug_slug = slugify(drug)
    dataset_slug = slugify(dataset)
    stem = str(model_path.stem)
    prefix = f"{drug_slug}_{dataset_slug}_"
    if not stem.startswith(prefix):
        raise ValueError(f"checkpoint name {stem!r} does not start with {prefix!r}; pass --analysis_data_path")
    parts = [p for p in stem[len(prefix):].split("_") if p]
    if len(parts) < 2 or not parts[0].isdigit():
        raise ValueError(f"checkpoint name {stem!r} has no timestamp token; pass --analysis_data_path")
    model_suffix = "_".join(parts[1:])
    expected = experiment_dir / "analysis_data" / drug_slug / dataset_slug / f"analysis_data_{model_suffix}.pth"
    if not expected.is_file():
        raise FileNotFoundError(f"analysis_data not found: {expected}")
    return expected

def _load_analysis_payload(path: Path) -> Dict[str, Any]:
    if path.suffix == ".json":
        with path.open("r", encoding="utf-8") as f:
            return json.load(f)
    obj = torch.load(str(path), map_location="cpu")
    if not isinstance(obj, dict):
        raise ValueError(f"analysis_data is not a dictionary: {path}")
    obj = dict(obj)
    obj["_loaded_path"] = str(path)
    return obj


def _predict_probabilities(
    model: GeneSegmentDrugResistanceModel,
    samples: Sequence[Dict[str, Any]],
    *,
    use_flat_sequence: bool,
    device: torch.device,
    batch_size: int,
) -> np.ndarray:
    if not samples:
        return np.asarray([], dtype=float)

    dataset = GeneSegmentDataset(list(samples), use_flat_sequence=use_flat_sequence)
    loader = DataLoader(dataset, batch_size=max(1, int(batch_size)), collate_fn=collate_fn)
    probs: List[float] = []

    model.eval()
    with torch.no_grad():
        for batch in loader:
            batch_dev = _prepare_batch_to_device(batch, device)
            logits, _aux = model(
                batch_dev["gene_input_ids_list"],
                batch_dev["gene_attention_masks_list"],
                gene_position_ids_list=batch_dev["gene_position_ids_list"],
                gene_weights_list=batch_dev["gene_weights_list"],
                gene_aa_ref_ids_list=batch_dev["gene_aa_ref_ids_list"],
                gene_aa_alt_ids_list=batch_dev["gene_aa_alt_ids_list"],
                gene_event_type_ids_list=batch_dev["gene_event_type_ids_list"],
                gene_nt_signature_ids_list=batch_dev["gene_nt_signature_ids_list"],
                gene_af_values_list=batch_dev.get("gene_af_values_list"),
                gene_af_missing_list=batch_dev.get("gene_af_missing_list"),
                gene_tag_ids_list=batch_dev["gene_tag_ids_list"],
                lineage_ids=batch_dev["lineage_ids"],
            )
            batch_prob = F.softmax(logits, dim=-1)[:, 1].detach().cpu().numpy().astype(float)
            probs.extend(batch_prob.tolist())

    return np.asarray(probs, dtype=float)


def _mask_segment_positions(segment: Dict[str, Any], positions: Sequence[int], pad_token_id: int = 0) -> Dict[str, Any]:
    seg = copy.deepcopy(segment)
    pos_set = {int(p) for p in positions if int(p) >= 0}
    if not pos_set:
        return seg

    def _mask_array(key: str, pad_value: int) -> None:
        arr = seg.get(key)
        if arr is None:
            return
        arr_np = np.asarray(arr).copy()
        for pos in pos_set:
            if 0 <= pos < arr_np.shape[0]:
                arr_np[pos] = pad_value
        seg[key] = arr_np

    _mask_array("input_ids", pad_token_id)
    _mask_array("attention_mask", 0)
    _mask_array("position_ids", 0)
    _mask_array("aa_ref_ids", 0)
    _mask_array("aa_alt_ids", 0)
    _mask_array("event_type_ids", 0)
    _mask_array("nt_signature_ids", 0)
    _mask_array("af_values", 0.0)
    _mask_array("af_missing", 1.0)
    _mask_array("gene_tag_ids", 0)
    return seg


def _build_sample_for_masking(sample: Dict[str, Any], use_flat_sequence: bool) -> Dict[str, Any]:
    clone = copy.deepcopy(sample)
    if use_flat_sequence and clone.get("flat_gene_segments"):
        clone["flat_gene_segments"] = copy.deepcopy(clone["flat_gene_segments"])
    else:
        clone["gene_segments"] = copy.deepcopy(clone.get("gene_segments", []))
    return clone


def _get_effective_segments(sample: Dict[str, Any], use_flat_sequence: bool) -> List[Dict[str, Any]]:
    if use_flat_sequence and sample.get("flat_gene_segments"):
        return list(sample["flat_gene_segments"])
    return list(sample.get("gene_segments", []))


def _get_unique_gene_names_from_sample(
    sample: Dict[str, Any],
    use_flat_sequence: bool,
    gene_name_by_tag: Dict[int, str],
) -> List[str]:
    if not use_flat_sequence:
        return [str(seg.get("gene_name")) for seg in _get_effective_segments(sample, use_flat_sequence) if str(seg.get("gene_name"))]

    segment = _get_effective_segments(sample, use_flat_sequence)
    if not segment:
        return []
    seg = segment[0]
    gene_tag_ids = np.asarray(seg.get("gene_tag_ids", []), dtype=np.int64)
    gene_names: List[str] = []
    seen: set[str] = set()
    for idx in range(1, max(0, len(gene_tag_ids) - 1)):
        tag_id = int(gene_tag_ids[idx])
        if tag_id <= 0:
            continue
        gene_name = gene_name_by_tag.get(tag_id, "")
        if not gene_name or gene_name in seen:
            continue
        seen.add(gene_name)
        gene_names.append(gene_name)
    return gene_names


def _build_gene_tag_vocab(genes_meta: Sequence[Dict[str, Any]]) -> Dict[str, int]:
    gene_tag_vocab: Dict[str, int] = {}
    for idx, gene in enumerate(genes_meta):
        gene_name = _normalize_text(gene.get("name") or gene.get("gene_name") or gene.get("GenGrid"))
        if not gene_name:
            continue
        gene_tag_vocab[gene_name] = idx + 1
    return gene_tag_vocab


def _infer_use_flat_sequence(analysis_data: Dict[str, Any], strains: Sequence[Dict[str, Any]]) -> bool:
    if "use_flat_sequence_mode" in analysis_data:
        return bool(analysis_data.get("use_flat_sequence_mode"))
    for strain in strains:
        flat = strain.get("flat_gene_segments")
        if isinstance(flat, list) and flat:
            return True
    return False


def _load_model(
    *,
    model_path: Path,
    feature_vocabs: Dict[str, Any],
    model_config: Optional[Dict[str, Any]],
    device: torch.device,
) -> GeneSegmentDrugResistanceModel:
    checkpoint = torch.load(str(model_path), map_location="cpu")

    def _ckpt_rows(key: str) -> Optional[int]:
        tensor = checkpoint.get(key)
        if isinstance(tensor, torch.Tensor) and tensor.ndim >= 1:
            return int(tensor.shape[0])
        return None

    if model_config is not None:
        hidden_size = int(model_config["hidden_size"])
        token_vocab_size = int(model_config["token_vocab_size"])
        aa_ref_vocab_size = int(model_config["aa_ref_vocab_size"])
        aa_alt_vocab_size = int(model_config["aa_alt_vocab_size"])
        event_type_vocab_size = int(model_config["event_type_vocab_size"])
        nt_signature_vocab_size = int(model_config["nt_signature_vocab_size"])
        gene_tag_vocab_size = int(model_config["gene_tag_vocab_size"])
        num_gene_pool_heads = int(model_config["num_gene_pool_heads"])
        legacy_component_fusion = bool(model_config["legacy_component_fusion"])
        dropout = float(model_config.get("dropout", 0.1))
        aa_ref_pad_idx = int(model_config.get("aa_ref_pad_idx", 0))
        aa_alt_pad_idx = int(model_config.get("aa_alt_pad_idx", 0))
        event_type_pad_idx = int(model_config.get("event_type_pad_idx", 0))
        nt_signature_pad_idx = int(model_config.get("nt_signature_pad_idx", 0))
        ge = model_config.get("gene_encoder", {}) or {}
        gene_encoder_num_layers = int(ge.get("num_layers", 4))
        gene_encoder_num_heads = int(ge.get("num_heads", 8))
        rbf = model_config.get("rbf_position_encoder", {}) or {}
        rbf_num_anchors = int(rbf.get("num_anchors", 512))
        rbf_sigma = float(rbf.get("sigma", 25.0))
        film_cfg = model_config.get("film", {}) or {}
        lineage_embed_dim = int(film_cfg.get("lineage_embed_dim", 32))
        num_lineages = int(model_config.get("num_lineages", 5))
        # Prefer checkpoint shapes if config and checkpoint disagree.
        token_vocab_size = _ckpt_rows("gene_encoder.embeddings.weight") or token_vocab_size
        aa_ref_vocab_size = _ckpt_rows("aa_ref_embedding.weight") or aa_ref_vocab_size
        aa_alt_vocab_size = _ckpt_rows("aa_alt_embedding.weight") or aa_alt_vocab_size
        event_type_vocab_size = _ckpt_rows("event_type_embedding.weight") or event_type_vocab_size
        nt_signature_vocab_size = _ckpt_rows("nt_signature_embedding.weight") or nt_signature_vocab_size
        gene_tag_vocab_size = _ckpt_rows("gene_tag_embedding.weight") or gene_tag_vocab_size
        if _ckpt_rows("gene_pool_queries") is not None:
            num_gene_pool_heads = int(_ckpt_rows("gene_pool_queries"))
        if _ckpt_rows("simple_lineage_head.weight") is not None:
            num_lineages = int(_ckpt_rows("simple_lineage_head.weight"))
    else:
        hidden_size = int(checkpoint["gene_encoder.embeddings.weight"].shape[1])
        token_vocab_size = int(checkpoint["gene_encoder.embeddings.weight"].shape[0])
        aa_ref_vocab_size = int(checkpoint["aa_ref_embedding.weight"].shape[0])
        aa_alt_vocab_size = int(checkpoint["aa_alt_embedding.weight"].shape[0])
        event_type_vocab_size = int(checkpoint["event_type_embedding.weight"].shape[0])
        nt_signature_vocab_size = int(checkpoint["nt_signature_embedding.weight"].shape[0])
        gene_tag_vocab_size = int(checkpoint["gene_tag_embedding.weight"].shape[0])
        num_gene_pool_heads = int(checkpoint["gene_pool_queries"].shape[0])
        legacy_component_fusion = not any(str(key).startswith("content_fuse.") for key in checkpoint.keys())
        dropout = 0.1
        aa_ref_pad_idx = feature_vocabs.get("aa_ref_pad_id", 0)
        aa_alt_pad_idx = feature_vocabs.get("aa_alt_pad_id", 0)
        event_type_pad_idx = feature_vocabs.get("event_type_pad_id", 0)
        nt_signature_pad_idx = feature_vocabs.get("nt_signature_pad_id", 0)
        gene_encoder_num_layers = len([k for k in checkpoint.keys() if k.startswith("gene_encoder.encoder.layers.") and k.endswith(".norm1.weight")]) or 4
        gene_encoder_num_heads = 8
        rbf_num_anchors = int(checkpoint["rbf_anchor_embeddings.weight"].shape[0]) if "rbf_anchor_embeddings.weight" in checkpoint else 512
        rbf_sigma = 25.0
        lineage_embed_dim = int(checkpoint["lineage_embedding.weight"].shape[1]) if "lineage_embedding.weight" in checkpoint else 32
        num_lineages = int(checkpoint["simple_lineage_head.weight"].shape[0]) if "simple_lineage_head.weight" in checkpoint else 5

    if _ckpt_rows("gene_tag_embedding.weight") and _ckpt_rows("gene_tag_embedding.weight") != gene_tag_vocab_size:
        print(
            f"[config] gene_tag_vocab_size config={gene_tag_vocab_size} != checkpoint={_ckpt_rows('gene_tag_embedding.weight')}; using the checkpoint value"
        )
        gene_tag_vocab_size = int(_ckpt_rows("gene_tag_embedding.weight"))

    model = GeneSegmentDrugResistanceModel(
        token_vocab_size=token_vocab_size,
        aa_ref_vocab_size=aa_ref_vocab_size,
        aa_alt_vocab_size=aa_alt_vocab_size,
        event_type_vocab_size=event_type_vocab_size,
        nt_signature_vocab_size=nt_signature_vocab_size,
        aa_ref_pad_idx=aa_ref_pad_idx,
        aa_alt_pad_idx=aa_alt_pad_idx,
        event_type_pad_idx=event_type_pad_idx,
        nt_signature_pad_idx=nt_signature_pad_idx,
        gene_tag_vocab_size=gene_tag_vocab_size,
        dropout=dropout,
        num_lineages=num_lineages,
        num_gene_pool_heads=num_gene_pool_heads,
        hidden_size=hidden_size,
        legacy_component_fusion=legacy_component_fusion,
        gene_encoder_num_layers=gene_encoder_num_layers,
        gene_encoder_num_heads=gene_encoder_num_heads,
        rbf_num_anchors=rbf_num_anchors,
        rbf_sigma=rbf_sigma,
        lineage_embed_dim=lineage_embed_dim,
    )

    missing_keys, unexpected_keys = model.load_state_dict(checkpoint, strict=False)
    if legacy_component_fusion:
        expected_missing_prefixes = ("content_fuse.", "location_fuse.", "component_fuse.")
        missing_keys = [key for key in missing_keys if not key.startswith(expected_missing_prefixes)]
        print("[compat] legacy checkpoint detected; using sum-fusion forward path")
    if missing_keys:
        print(f"[warn] Missing keys: {missing_keys}")
    if unexpected_keys:
        print(f"[warn] Unexpected keys: {unexpected_keys}")
    model.to(device)
    model.eval()
    return model


def _resolve_split_filter(
    strains: Sequence[Dict[str, Any]],
    split_by_strain: Dict[str, str],
    split: str,
) -> List[Dict[str, Any]]:
    target = str(split or "all").strip().lower()
    if target in {"", "all"}:
        return list(strains)
    if not split_by_strain:
        return list(strains)
    return [
        strain
        for strain in strains
        if str(split_by_strain.get(str(strain.get("strain_id")), "")).strip().lower() == target
    ]


def _predict_single_prob(
    model: GeneSegmentDrugResistanceModel,
    sample: Dict[str, Any],
    *,
    use_flat_sequence: bool,
    device: torch.device,
    batch_size: int,
) -> float:
    probs = _predict_probabilities(model, [sample], use_flat_sequence=use_flat_sequence, device=device, batch_size=batch_size)
    return float(probs[0]) if probs.size else float("nan")


def _build_mutation_records_for_strain(
    *,
    sample: Dict[str, Any],
    sample_index: int,
    strain_split: str,
    base_prob: float,
    ablated_probs: Sequence[float],
    gene_name_by_tag: Dict[int, str],
    use_flat_sequence: bool,
) -> List[Dict[str, Any]]:
    records: List[Dict[str, Any]] = []
    segments = _get_effective_segments(sample, use_flat_sequence)
    if not segments:
        return records

    if use_flat_sequence:
        seg = segments[0]
        input_ids = np.asarray(seg.get("input_ids", []), dtype=np.int64)
        gene_tag_ids = np.asarray(seg.get("gene_tag_ids", []), dtype=np.int64)
        events = list(seg.get("events", []) or [])
        for idx, event in enumerate(events):
            pos = idx + 1  # skip CLS
            if pos >= len(input_ids) - 1:
                break
            gene_tag_id = int(gene_tag_ids[pos]) if pos < len(gene_tag_ids) else 0
            genegrid_name = gene_name_by_tag.get(gene_tag_id, _normalize_text(seg.get("gene_name")))
            gene_name = resolve_display_gene_for_event(
                genegrid_name=genegrid_name,
                event=event,
                fallback_gene=genegrid_name,
            )
            site_position = int(event.get("site_index_1based") or event.get("event_anchor_value") or pos)
            mutation_label = _normalize_text(
                event.get("mutation_type_label")
                or event.get("nt_signature_token")
                or event.get("event_type")
            )
            event_type = _normalize_text(event.get("event_type"))
            site_label = _sanitize_site_label(
                event.get("aa_site_label") or event.get("site_label") or f"site{site_position}",
                gene_name=gene_name,
            )
            site_label = _resolve_precise_site_label(
                event=event,
                gene_name=gene_name,
                site_label=site_label,
                mutation_label=mutation_label,
            )
            local_site_label = local_hgvs_label_for_event(
                gene_name=gene_name,
                event=event,
                mutation_label=mutation_label,
                fallback_site_label=site_label,
            )
            if local_site_label:
                site_label = _sanitize_site_label(local_site_label, gene_name=gene_name)
            # Prefer nucleotide-level signature for synonymous variants
            nt_sig = _normalize_text(event.get("nt_signature_token") or event.get("nt_signature") or "")
            is_syn = bool(event.get("is_synonymous", False)) or ("p.Syn" in (site_label or "")) or (mutation_label == "p.Syn")
            if is_syn and nt_sig:
                # Keep synonymous mutations in HGVS-like form; do not fallback to raw nt signature.
                if not ("p." in site_label or "c." in site_label or "n." in site_label):
                    continue

            if not _is_standard_mutation_format(site_label=site_label, mutation_label=mutation_label):
                continue

            mutation_key = f"{gene_name}||{site_label or site_position}||{mutation_label or event_type}"
            masked_prob = float(ablated_probs[idx]) if idx < len(ablated_probs) else float("nan")
            signed = float(base_prob - masked_prob)
            records.append(
                {
                    "drug": sample.get("drug", ""),
                    "dataset": sample.get("dataset", ""),
                    "split": strain_split,
                    "strain_id": str(sample.get("strain_id")),
                    "base_prob": float(base_prob),
                    "masked_prob": masked_prob,
                    "importance_signed": signed,
                    "importance_abs": float(abs(signed)),
                    "gene_name": gene_name,
                    "genegrid_name": genegrid_name,
                    "gene_tag_id": int(gene_tag_id),
                    "site_position": int(site_position),
                    "mutation_label": mutation_label,
                    "event_type": event_type,
                    "site_label": site_label,
                    "mutation_key": mutation_key,
                    "event_index": int(idx),
                    "is_synonymous": bool(event.get("is_synonymous", False)),
                    "is_coding_region": int(event.get("in_coding_region", 0)),
                    "cohort": str(sample.get("cohort", "development")),
                    "cohort_role": str(sample.get("cohort_role", "model_development")),
                }
            )
    else:
        # Non-flat fallback: use each gene segment as a single gene unit.
        for gene_idx, seg in enumerate(segments):
            gene_name = _normalize_text(seg.get("gene_name"))
            masked_prob = float(ablated_probs[gene_idx]) if gene_idx < len(ablated_probs) else float("nan")
            signed = float(base_prob - masked_prob)
            records.append(
                {
                    "drug": sample.get("drug", ""),
                    "dataset": sample.get("dataset", ""),
                    "split": strain_split,
                    "strain_id": str(sample.get("strain_id")),
                    "base_prob": float(base_prob),
                    "masked_prob": masked_prob,
                    "importance_signed": signed,
                    "importance_abs": float(abs(signed)),
                    "gene_name": gene_name,
                    "gene_tag_id": int(gene_idx + 1),
                    "site_position": int(gene_idx + 1),
                    "mutation_label": "GENE",
                    "event_type": "gene_ablation",
                    "site_label": _sanitize_site_label(gene_name, gene_name=gene_name),
                    "mutation_key": f"{gene_name}||GENE",
                    "event_index": int(gene_idx),
                    "is_synonymous": False,
                    "is_coding_region": 1,
                    "cohort": str(sample.get("cohort", "development")),
                    "cohort_role": str(sample.get("cohort_role", "model_development")),
                }
            )
    return records


def _build_gene_records_for_strain(
    *,
    sample: Dict[str, Any],
    strain_split: str,
    base_prob: float,
    ablated_probs: Sequence[float],
    gene_names: Sequence[str],
) -> List[Dict[str, Any]]:
    records: List[Dict[str, Any]] = []
    for idx, gene_name in enumerate(gene_names):
        masked_prob = float(ablated_probs[idx]) if idx < len(ablated_probs) else float("nan")
        signed = float(base_prob - masked_prob)
        records.append(
            {
                "drug": sample.get("drug", ""),
                "dataset": sample.get("dataset", ""),
                "split": strain_split,
                "strain_id": str(sample.get("strain_id")),
                "base_prob": float(base_prob),
                "masked_prob": masked_prob,
                "importance_signed": signed,
                "importance_abs": float(abs(signed)),
                "gene_name": gene_name,
                "gene_key": gene_name,
                "gene_rank": int(idx + 1),
                "cohort": str(sample.get("cohort", "development")),
                "cohort_role": str(sample.get("cohort_role", "model_development")),
            }
        )
    return records


def _aggregate_effects(
    df: pd.DataFrame,
    group_cols: Sequence[str],
    *,
    value_col: str = "importance_signed",
    alpha: float = 0.95,
    n_bootstrap: int = 1000,
    seed: int = 42,
) -> pd.DataFrame:
    if df is None or df.empty:
        return pd.DataFrame()

    rows: List[Dict[str, Any]] = []
    for keys, group in df.groupby(list(group_cols), dropna=False):
        if not isinstance(keys, tuple):
            keys = (keys,)
        row = {col: val for col, val in zip(group_cols, keys)}
        values = pd.to_numeric(group[value_col], errors="coerce").dropna().to_numpy(dtype=float)
        row["count"] = int(values.size)
        row["mean_signed_importance"] = float(np.mean(values)) if values.size else float("nan")
        row["median_signed_importance"] = float(np.median(values)) if values.size else float("nan")
        row["std_signed_importance"] = float(np.std(values, ddof=1)) if values.size > 1 else float("nan")
        row["mean_abs_importance"] = float(np.mean(np.abs(values))) if values.size else float("nan")
        low, high = _bootstrap_mean_ci(values, alpha=alpha, n_bootstrap=n_bootstrap, seed=seed)
        row["ci_low"] = low
        row["ci_high"] = high
        row["ci_cross_zero"] = bool(np.isfinite(low) and np.isfinite(high) and low <= 0.0 <= high)
        rows.append(row)

    out = pd.DataFrame(rows)
    if not out.empty:
        out = out.sort_values(["mean_abs_importance", "count"], ascending=[False, False]).reset_index(drop=True)
        if "site_label" in out.columns:
            out["site_label"] = out["site_label"].map(lambda x: _sanitize_site_label(x))
    return out


def _prepare_variant_sample(
    sample: Dict[str, Any],
    *,
    use_flat_sequence: bool,
    mutate_flat_segment: Optional[Tuple[int, Sequence[int]]] = None,
    mutate_gene_segments: Optional[Dict[int, Sequence[int]]] = None,
    pad_token_id: int = 0,
) -> Dict[str, Any]:
    clone = _build_sample_for_masking(sample, use_flat_sequence)
    if use_flat_sequence:
        seg = clone["flat_gene_segments"][0]
        if mutate_flat_segment is not None:
            _, positions = mutate_flat_segment
            clone["flat_gene_segments"][0] = _mask_segment_positions(seg, positions, pad_token_id=pad_token_id)
    else:
        segs = clone.get("gene_segments", [])
        if mutate_gene_segments:
            for seg_idx, positions in mutate_gene_segments.items():
                if 0 <= seg_idx < len(segs):
                    segs[seg_idx] = _mask_segment_positions(segs[seg_idx], positions, pad_token_id=pad_token_id)
    return clone


def analyze_drug(
    *,
    experiment_dir: Path,
    dataset: str,
    drug: str,
    split: str,
    model_path: Path,
    analysis_data_path: Path,
    output_dir: Path,
    device: torch.device,
    batch_size: int,
    use_gpu: Optional[int],
    max_strains: int,
    bootstrap_iters: int,
    bootstrap_alpha: float,
    seed: int,
    run_gene_interactions: bool,
    max_interaction_genes_per_strain: int,
) -> Dict[str, Any]:
    analysis_data = _load_analysis_payload(analysis_data_path)
    model_config = _load_model_config(experiment_dir)

    feature_vocabs = {
        "aa_ref_vocab": analysis_data.get("feature_vocabs", {}).get("aa_ref_vocab", {}),
        "aa_alt_vocab": analysis_data.get("feature_vocabs", {}).get("aa_alt_vocab", {}),
        "event_type_vocab": analysis_data.get("feature_vocabs", {}).get("event_type_vocab", {}),
        "nt_signature_vocab": analysis_data.get("feature_vocabs", {}).get("nt_signature_vocab", {}),
    }
    if not feature_vocabs["aa_ref_vocab"]:
        processed_root = analysis_data.get("processed_input_root")
        if processed_root:
            root = Path(str(processed_root)).expanduser()
            loaded = load_processed_feature_vocabs(root)
            feature_vocabs = {
                "aa_ref_vocab": loaded["aa_ref_vocab"],
                "aa_alt_vocab": loaded["aa_alt_vocab"],
                "event_type_vocab": loaded["event_type_vocab"],
                "nt_signature_vocab": loaded["nt_signature_vocab"],
                "aa_ref_pad_id": loaded["aa_ref_pad_id"],
                "aa_alt_pad_id": loaded["aa_alt_pad_id"],
                "event_type_pad_id": loaded["event_type_pad_id"],
                "nt_signature_pad_id": loaded["nt_signature_pad_id"],
                "token_vocab": loaded["token_vocab"],
                "token_vocab_size": loaded["token_vocab_size"],
                "aa_ref_vocab_size": loaded["aa_ref_vocab_size"],
                "aa_alt_vocab_size": loaded["aa_alt_vocab_size"],
                "event_type_vocab_size": loaded["event_type_vocab_size"],
                "nt_signature_vocab_size": loaded["nt_signature_vocab_size"],
            }

    strains = list(analysis_data.get("all_strains_data", []) or [])
    if not strains:
        raise ValueError(f"analysis_data does not contain all_strains_data: {analysis_data_path}")

    split_by_strain = {str(k): str(v).strip().lower() for k, v in (analysis_data.get("split_by_strain", {}) or {}).items()}
    selected_strains = _resolve_split_filter(strains, split_by_strain, split)
    if int(max_strains) > 0:
        selected_strains = list(selected_strains[: int(max_strains)])
    if not selected_strains:
        raise ValueError(f"No samples remain after split={split}; please check split_by_strain in analysis_data")

    if analysis_data.get("genes"):
        gene_tag_vocab = _build_gene_tag_vocab(analysis_data.get("genes", []))
    else:
        gene_names_fallback: List[str] = []
        for strain in selected_strains:
            for seg in strain.get("flat_gene_segments", []) or strain.get("gene_segments", []):
                gene_name = _normalize_text(seg.get("gene_name"))
                if gene_name and gene_name not in gene_names_fallback:
                    gene_names_fallback.append(gene_name)
        gene_tag_vocab = {g: i + 1 for i, g in enumerate(gene_names_fallback)}
    gene_name_by_tag = {idx: gene for gene, idx in gene_tag_vocab.items()}

    use_flat_sequence = _infer_use_flat_sequence(analysis_data, selected_strains)
    if not use_flat_sequence:
        print("[warn] analysis_data is not marked as flat-sequence mode; falling back to gene_segments. Gene-level analysis will still run, but interpretation will be coarser")

    model = _load_model(
        model_path=model_path,
        feature_vocabs=feature_vocabs,
        model_config=model_config,
        device=device,
    )

    print(f"[load] Model file: {model_path}")
    print(f"[load] analysis_data: {analysis_data_path}")
    print(f"[info] Selected samples: {len(selected_strains)} / {len(strains)} (split={split})")
    print(f"[info] use_flat_sequence_mode={use_flat_sequence}")

    mutation_rows: List[Dict[str, Any]] = []
    gene_rows: List[Dict[str, Any]] = []
    interaction_rows: List[Dict[str, Any]] = []

    for strain_idx, sample in enumerate(selected_strains):
        strain_id = str(sample.get("strain_id"))
        strain_split = str(split_by_strain.get(strain_id, split)).lower() if split != "all" else str(split_by_strain.get(strain_id, "all")).lower()
        base_sample = copy.deepcopy(sample)
        base_sample["drug"] = drug
        base_sample["dataset"] = dataset

        base_prob = _predict_single_prob(
            model,
            base_sample,
            use_flat_sequence=use_flat_sequence,
            device=device,
            batch_size=batch_size,
        )

        if use_flat_sequence:
            seg = _get_effective_segments(base_sample, use_flat_sequence)[0]
            input_ids = np.asarray(seg.get("input_ids", []), dtype=np.int64)
            events = list(seg.get("events", []) or [])
            gene_tag_ids = np.asarray(seg.get("gene_tag_ids", []), dtype=np.int64)

            # Mutation-level ablation: one event token at a time.
            mutation_variant_samples: List[Dict[str, Any]] = []
            mutation_meta_positions: List[int] = []
            for event_idx, event in enumerate(events):
                pos = event_idx + 1
                if pos >= len(input_ids) - 1:
                    break
                if int(input_ids[pos]) == 0:
                    continue
                mutation_variant_samples.append(
                    _prepare_variant_sample(
                        base_sample,
                        use_flat_sequence=True,
                        mutate_flat_segment=(0, [pos]),
                        pad_token_id=0,
                    )
                )
                mutation_meta_positions.append(pos)

            mutation_probs = _predict_probabilities(
                model,
                mutation_variant_samples,
                use_flat_sequence=True,
                device=device,
                batch_size=batch_size,
            )
            mutation_rows.extend(
                _build_mutation_records_for_strain(
                    sample=base_sample,
                    sample_index=strain_idx,
                    strain_split=strain_split,
                    base_prob=base_prob,
                    ablated_probs=mutation_probs,
                    gene_name_by_tag=gene_name_by_tag,
                    use_flat_sequence=True,
                )
            )

            # Gene-level ablation: mask all tokens of one gene tag.
            gene_names = _get_unique_gene_names_from_sample(base_sample, True, gene_name_by_tag)
            gene_variant_samples: List[Dict[str, Any]] = []
            for gene_name in gene_names:
                tag_id = int(gene_tag_vocab.get(gene_name, 0))
                if tag_id <= 0:
                    continue
                positions = [idx for idx in range(1, len(gene_tag_ids) - 1) if int(gene_tag_ids[idx]) == tag_id]
                if not positions:
                    continue
                gene_variant_samples.append(
                    _prepare_variant_sample(
                        base_sample,
                        use_flat_sequence=True,
                        mutate_flat_segment=(0, positions),
                        pad_token_id=0,
                    )
                )

            gene_probs = _predict_probabilities(
                model,
                gene_variant_samples,
                use_flat_sequence=True,
                device=device,
                batch_size=batch_size,
            )
            gene_row_block = _build_gene_records_for_strain(
                sample=base_sample,
                strain_split=strain_split,
                base_prob=base_prob,
                ablated_probs=gene_probs,
                gene_names=gene_names[: len(gene_probs)],
            )
            gene_rows.extend(gene_row_block)

            gene_importance_ranked = sorted(
                zip(gene_names[: len(gene_probs)], gene_probs, strict=False),
                key=lambda item: abs(float(base_prob - float(item[1]))),
                reverse=True,
            )

            # Optional second-order interaction analysis.
            if run_gene_interactions and len(gene_names) >= 2:
                limited_gene_names = [g for g, _ in gene_importance_ranked[: max(2, int(max_interaction_genes_per_strain))]]
                single_gene_prob_map: Dict[str, float] = {}
                for gene_name, prob in zip(gene_names, gene_probs, strict=False):
                    single_gene_prob_map[gene_name] = float(prob)

                pair_samples: List[Dict[str, Any]] = []
                pair_meta: List[Tuple[str, str]] = []
                for i in range(len(limited_gene_names)):
                    for j in range(i + 1, len(limited_gene_names)):
                        g1 = limited_gene_names[i]
                        g2 = limited_gene_names[j]
                        t1 = int(gene_tag_vocab.get(g1, 0))
                        t2 = int(gene_tag_vocab.get(g2, 0))
                        if t1 <= 0 or t2 <= 0:
                            continue
                        positions = [
                            idx
                            for idx in range(1, len(gene_tag_ids) - 1)
                            if int(gene_tag_ids[idx]) in {t1, t2}
                        ]
                        if not positions:
                            continue
                        pair_samples.append(
                            _prepare_variant_sample(
                                base_sample,
                                use_flat_sequence=True,
                                mutate_flat_segment=(0, positions),
                                pad_token_id=0,
                            )
                        )
                        pair_meta.append((g1, g2))

                pair_probs = _predict_probabilities(
                    model,
                    pair_samples,
                    use_flat_sequence=True,
                    device=device,
                    batch_size=batch_size,
                )
                for (g1, g2), pair_prob in zip(pair_meta, pair_probs, strict=False):
                    s1 = float(single_gene_prob_map.get(g1, base_prob))
                    s2 = float(single_gene_prob_map.get(g2, base_prob))
                    pair_importance = float(base_prob - pair_prob)
                    interaction_signed = float(pair_importance - (base_prob - s1) - (base_prob - s2))
                    interaction_rows.append(
                        {
                            "drug": drug,
                            "dataset": dataset,
                            "split": strain_split,
                            "strain_id": strain_id,
                            "gene1": g1,
                            "gene2": g2,
                            "pair_key": f"{min(g1, g2)}||{max(g1, g2)}",
                            "base_prob": float(base_prob),
                            "single_prob_gene1": s1,
                            "single_prob_gene2": s2,
                            "pair_prob": float(pair_prob),
                            "pair_importance_signed": pair_importance,
                            "pair_interaction_signed": interaction_signed,
                            "pair_importance_abs": float(abs(pair_importance)),
                            "pair_interaction_abs": float(abs(interaction_signed)),
                        }
                    )
        else:
            # Fallback path for non-flat models: treat each gene segment as a unit.
            segments = _get_effective_segments(base_sample, use_flat_sequence)
            gene_variant_samples: List[Dict[str, Any]] = []
            gene_names: List[str] = []
            for seg_idx, seg in enumerate(segments):
                positions = [idx for idx in range(1, len(np.asarray(seg.get("input_ids", []))) - 1)]
                if not positions:
                    continue
                gene_variant_samples.append(
                    _prepare_variant_sample(
                        base_sample,
                        use_flat_sequence=False,
                        mutate_gene_segments={seg_idx: positions},
                        pad_token_id=0,
                    )
                )
                gene_names.append(_normalize_text(seg.get("gene_name")) or f"gene_{seg_idx + 1}")

            gene_probs = _predict_probabilities(
                model,
                gene_variant_samples,
                use_flat_sequence=False,
                device=device,
                batch_size=batch_size,
            )
            gene_rows.extend(
                _build_gene_records_for_strain(
                    sample=base_sample,
                    strain_split=strain_split,
                    base_prob=base_prob,
                    ablated_probs=gene_probs,
                    gene_names=gene_names,
                )
            )

    mutation_df = pd.DataFrame(mutation_rows)
    gene_df = pd.DataFrame(gene_rows)
    interaction_df = pd.DataFrame(interaction_rows)

    if not mutation_df.empty and "site_label" in mutation_df.columns:
        mutation_df["site_label"] = mutation_df.apply(
            lambda r: _sanitize_site_label(r.get("site_label"), gene_name=r.get("gene_name")),
            axis=1,
        )
    if not gene_df.empty and "gene_name" in gene_df.columns:
        gene_df["gene_name"] = gene_df["gene_name"].map(lambda x: _normalize_text(x))
        if "gene_key" in gene_df.columns:
            gene_df["gene_key"] = gene_df["gene_key"].map(lambda x: _normalize_text(x))

    mutation_summary = _aggregate_effects(
        mutation_df,
        group_cols=["drug", "dataset", "gene_name", "site_position", "mutation_label", "site_label"],
        value_col="importance_signed",
        alpha=bootstrap_alpha,
        n_bootstrap=bootstrap_iters,
        seed=seed,
    )
    gene_summary = _aggregate_effects(
        gene_df,
        group_cols=["drug", "dataset", "gene_name"],
        value_col="importance_signed",
        alpha=bootstrap_alpha,
        n_bootstrap=bootstrap_iters,
        seed=seed,
    )
    interaction_summary = _aggregate_effects(
        interaction_df,
        group_cols=["drug", "dataset", "pair_key", "gene1", "gene2"],
        value_col="pair_interaction_signed",
        alpha=bootstrap_alpha,
        n_bootstrap=bootstrap_iters,
        seed=seed,
    )

    output_dir.mkdir(parents=True, exist_ok=True)
    if not mutation_df.empty:
        mutation_df.to_csv(output_dir / "mutation_importance_per_strain.csv", index=False)
    if not mutation_summary.empty:
        mutation_summary.to_csv(output_dir / "mutation_importance.csv", index=False)
    if not gene_df.empty:
        gene_df.to_csv(output_dir / "gene_importance_per_strain.csv", index=False)
    if not gene_summary.empty:
        gene_summary.to_csv(output_dir / "gene_importance.csv", index=False)
    if run_gene_interactions and not interaction_df.empty:
        interaction_df.to_csv(output_dir / "gene_interaction_per_strain.csv", index=False)
    if run_gene_interactions and not interaction_summary.empty:
        interaction_summary.to_csv(output_dir / "gene_interaction.csv", index=False)

    manifest = {
        "timestamp": datetime.now().isoformat(timespec="seconds"),
        "drug": drug,
        "dataset": dataset,
        "split": split,
        "experiment_dir": str(experiment_dir),
        "model_path": str(model_path),
        "analysis_data_path": str(analysis_data_path),
        "n_strains_total": int(len(strains)),
        "n_strains_selected": int(len(selected_strains)),
        "n_mutation_rows": int(len(mutation_df)),
        "n_gene_rows": int(len(gene_df)),
        "n_interaction_rows": int(len(interaction_df)),
        "use_flat_sequence_mode": bool(use_flat_sequence),
        "run_gene_interactions": bool(run_gene_interactions),
        "max_interaction_genes_per_strain": int(max_interaction_genes_per_strain),
        "bootstrap_iters": int(bootstrap_iters),
        "bootstrap_alpha": float(bootstrap_alpha),
        "seed": int(seed),
    }
    with (output_dir / "analysis_manifest.json").open("w", encoding="utf-8") as f:
        json.dump(manifest, f, ensure_ascii=True, indent=2)

    print(f"[done] mutation rows={len(mutation_df)}, gene rows={len(gene_df)}, interaction rows={len(interaction_df)}")
    print(f"[done] outputs written to {output_dir}")
    return manifest


def _list_predictable_drugs(label_file: Path) -> List[Tuple[str, str]]:
    df = read_phenotype_csv(str(label_file))
    exclude = {"Run", "L_result", "source", "patric"}
    candidates: List[Tuple[str, str]] = []
    for col in df.columns:
        if col in exclude:
            continue
        vals = set(df[col].dropna().astype(str).str.strip().str.upper().tolist())
        if not vals.intersection({"S", "R"}):
            continue
        try:
            result_col, canonical_abbr = resolve_drug_abbreviations(col, df.columns.tolist())
        except Exception:
            continue
        candidates.append((result_col, canonical_abbr))
    seen = set()
    ordered: List[Tuple[str, str]] = []
    for result_col, canonical_abbr in candidates:
        key = (result_col, canonical_abbr)
        if key in seen:
            continue
        seen.add(key)
        ordered.append(key)
    return ordered


def main() -> None:
    parser = argparse.ArgumentParser(description="Model analysis for trained DR experiments")
    parser.add_argument("--experiment_dir", type=str, required=True, help="Experiment directory; must contain model_weights/ and analysis_data/")
    parser.add_argument("--data_root", type=str, default=str(DEFAULT_DATA_ROOT), help="Data root directory, used as an optional fallback")
    parser.add_argument("--dataset", type=str, choices=list(DATASET_TAGS), default="final")
    parser.add_argument("--drug", type=str, default="all", help="Drug abbreviation, or all to analyse every drug")
    parser.add_argument("--split", type=str, choices=["all", "train", "val", "test"], default="all")
    parser.add_argument("--model_path", type=str, default="", help="Path to the checkpoint (optional)")
    parser.add_argument("--analysis_data_path", type=str, default="", help="Path to analysis_data.pth (optional)")
    parser.add_argument("--batch_size", type=int, default=64, help="Inference batch size")
    parser.add_argument("--use_gpu", type=int, nargs="?", const=0, default=0, help="GPU index; pass a negative value to force CPU")
    parser.add_argument("--bootstrap_iters", type=int, default=1000, help="Number of bootstrap iterations for the 95%% CI")
    parser.add_argument("--bootstrap_alpha", type=float, default=0.95, help="CI coverage level")
    parser.add_argument("--seed", type=int, default=42, help="Random seed")
    parser.add_argument("--max_strains", type=int, default=0, help="Maximum number of strains to analyse; 0 means all")
    parser.add_argument("--run_gene_interactions", action="store_true", help="Run pairwise gene-ablation interaction analysis (optional, slow)")
    parser.add_argument("--max_interaction_genes_per_strain", type=int, default=12, help="Maximum number of genes per strain included in the interaction analysis")
    parser.add_argument("--output_dir", type=str, default="", help="Output directory (optional; default <experiment_dir>/analysis/<drug>/<dataset>_<split>)")

    args = parser.parse_args()

    experiment_dir = Path(args.experiment_dir).expanduser().resolve()
    data_root = Path(args.data_root).expanduser().resolve()

    if str(args.drug).strip().lower() == "all":
        label_file = data_root / f"{args.dataset}_result.csv"
        if not label_file.is_file():
            raise FileNotFoundError(f"Label file not found: {label_file}")
        drugs = _list_predictable_drugs(label_file)
        if not drugs:
            raise ValueError(f"No analyzable drugs could be parsed from {label_file}")
    else:
        label_file = data_root / f"{args.dataset}_result.csv"
        if not label_file.is_file():
            raise FileNotFoundError(f"Label file not found: {label_file}")
        phenotype_df = read_phenotype_csv(str(label_file))
        result_columns = [col for col in phenotype_df.columns if col != "Run"]
        result_column, canonical_abbr = resolve_drug_abbreviations(args.drug, result_columns)
        drugs = [(result_column, canonical_abbr)]

    model_config = _load_model_config(experiment_dir)
    if model_config is None:
        print("[warn] model_config.json not found; inferring model structure from the checkpoint")

    timestamp = datetime.now().strftime("%Y%m%d%H%M%S")
    summary_rows: List[Dict[str, Any]] = []

    for result_column, canonical_abbr in drugs:
        model_path = _find_model_path(experiment_dir, canonical_abbr, args.dataset, args.model_path or None)
        analysis_data_path = _find_analysis_data_path(
            experiment_dir,
            canonical_abbr,
            args.dataset,
            args.analysis_data_path or None,
            model_path=model_path,
        )
        if args.output_dir:
            output_dir = Path(args.output_dir).expanduser().resolve()
        else:
            output_dir = experiment_dir / "analysis" / slugify(canonical_abbr) / f"{args.dataset}_{args.split}"
        device = resolve_device(int(args.use_gpu))
        manifest = analyze_drug(
            experiment_dir=experiment_dir,
            dataset=args.dataset,
            drug=canonical_abbr,
            split=args.split,
            model_path=model_path,
            analysis_data_path=analysis_data_path,
            output_dir=output_dir,
            device=device,
            batch_size=args.batch_size,
            use_gpu=args.use_gpu,
            max_strains=args.max_strains,
            bootstrap_iters=args.bootstrap_iters,
            bootstrap_alpha=args.bootstrap_alpha,
            seed=args.seed,
            run_gene_interactions=bool(args.run_gene_interactions),
            max_interaction_genes_per_strain=int(args.max_interaction_genes_per_strain),
        )
        summary_rows.append(
            {
                "drug": canonical_abbr,
                "result_column": result_column,
                "output_dir": str(output_dir),
                "model_path": str(model_path),
                "analysis_data_path": str(analysis_data_path),
                "n_strains_selected": int(manifest["n_strains_selected"]),
                "n_mutation_rows": int(manifest["n_mutation_rows"]),
                "n_gene_rows": int(manifest["n_gene_rows"]),
                "n_interaction_rows": int(manifest["n_interaction_rows"]),
            }
        )

    summary_df = pd.DataFrame(summary_rows)
    summary_path = experiment_dir / "analysis" / f"analysis_summary_{args.dataset}_{args.split}_{timestamp}.csv"
    summary_path.parent.mkdir(parents=True, exist_ok=True)
    summary_df.to_csv(summary_path, index=False)
    print(f"[done] analysis summary written to {summary_path}")


if __name__ == "__main__":
    main()

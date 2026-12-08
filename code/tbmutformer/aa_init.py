import sys, os as _os
_SCRIPT_DIR = _os.path.dirname(_os.path.abspath(__file__))
if _SCRIPT_DIR not in sys.path:
    sys.path.insert(0, _SCRIPT_DIR)

from config import *

"""AA embedding initialization (physical properties, ESM2)."""
import os, json
from typing import List, Dict, Any, Tuple, Optional
from pathlib import Path
import numpy as np
import torch
import torch.nn.functional as F

# Underscore-prefixed helpers are exported explicitly
__all__ = [
    '_load_aa_properties', '_get_aa_property',
    'build_aa_property_matrix', 'build_aa_esm2_matrix',
    '_load_esm2_reference_payload', '_build_esm2_projection',
    '_compute_gene_disruption_score',
    '_AA_PROPERTIES_CACHED', '_DEFAULT_ESM2_MODEL_NAME',
    '_ESM2_REFERENCE_CACHE',
]


def _load_aa_properties():
    """Load the amino-acid property table from BioPython.

    Each AA -> (hydropathy (KD), molecular weight/100, isoelectric point, flexibility, BLOSUM62 conservation)
    All values are read from BioPython at runtime; nothing is hard-coded.
    """
    try:
        from Bio.SeqUtils.ProtParam import ProteinAnalysis, ProtParamData
        from Bio.Align import substitution_matrices
        kd = ProtParamData.kd           # Kyte-Doolittle hydropathy
        flex = ProtParamData.Flex       # flexibility (Karplus-Schulz)
        blosum62 = substitution_matrices.load('BLOSUM62')
        _BLOSUM_MAX = max(blosum62[aa][aa] for aa in _AA_1TO3)
    except ImportError:
        print("[init_aa] BioPython unavailable; random initialization will be used")
        return None

    props = {}
    for aa1, aa3 in _AA_1TO3.items():
        try:
            pa = ProteinAnalysis(aa1)
            mw = pa.molecular_weight() / 100.0
            pi = pa.isoelectric_point()
        except Exception:
            mw, pi = 0.0, 7.0
        hydro = kd.get(aa1, 0.0)
        flex_val = flex.get(aa1, 1.0)
        blosum_self = float(blosum62.get((aa1, aa1), blosum62.get(aa1, {}).get(aa1, 4)))
        blosum_norm = blosum_self / max(_BLOSUM_MAX, 1)
        props[aa3] = (hydro, mw, pi, flex_val, blosum_norm)
    return props

_AA_PROPERTIES_CACHED = _load_aa_properties()

def _get_aa_property(aa3: str, dim: int) -> float:
    """Return the property value of a given AA along a given dimension."""
    if _AA_PROPERTIES_CACHED is not None and aa3 in _AA_PROPERTIES_CACHED:
        return _AA_PROPERTIES_CACHED[aa3][dim]
    return 0.0

def build_aa_property_matrix(aa_vocab: Dict[str, int], hidden_size: int) -> torch.Tensor:
    """Initialise the AA embedding matrix from physicochemical properties.

    For each token in the vocabulary:
    - the 20 standard AAs -> BioPython property vector projected to hidden_size
    - special tokens (PAD/UNK/[NONCODING]/[SYN]/[FS]/Ter/*) -> keep their random initialisation
    """
    num_tokens = len(aa_vocab)
    raw_features = torch.zeros(num_tokens, AA_PROPERTY_DIM)

    if _AA_PROPERTIES_CACHED is not None:
        for token, idx in aa_vocab.items():
            props = _AA_PROPERTIES_CACHED.get(token)
            if props is not None:
                raw_features[idx] = torch.tensor(props, dtype=torch.float)

        # Standardise over standard AAs only; special tokens stay at zero
        aa_indices = torch.tensor(
            [idx for token, idx in aa_vocab.items() if token in _AA_PROPERTIES_CACHED],
            dtype=torch.long,
        )
        if len(aa_indices) > 0:
            aa_feats = raw_features[aa_indices]
            mean = aa_feats.mean(dim=0, keepdim=True)
            std = aa_feats.std(dim=0, keepdim=True).clamp_min(1e-6)
            raw_features[aa_indices] = (aa_feats - mean) / std

        proj = torch.nn.Linear(AA_PROPERTY_DIM, hidden_size, bias=False)
        with torch.no_grad():
            initialized = proj(raw_features)
        return initialized
    else:
        print("[init_aa] BioPython unavailable; falling back to random initialization")
        return None

_DEFAULT_ESM2_MODEL_NAME = 'facebook/esm2_t33_650M_UR50D'

_ESM2_REFERENCE_CACHE: Dict[str, Dict[str, Any]] = {}

def _map_aa_vocab_token_to_esm2_token(token: str) -> Optional[str]:
    token_str = str(token).strip()
    if token_str in _AA_3TO1:
        return _AA_3TO1[token_str]
    if len(token_str) == 1 and token_str.upper() in _AA_1TO3:
        return token_str.upper()
    return None

def _load_esm2_reference_payload(
    model_name: str = _DEFAULT_ESM2_MODEL_NAME,
    local_path: Optional[str] = None,
) -> Dict[str, Any]:
    """Load the ESM-2 input embedding matrix from a local model directory.

    The directory must exist and contain the tokenizer and weights. There is no
    network download and no fallback to a different checkpoint.
    """
    if not local_path:
        raise ValueError("--aa_init esm2 requires --esm2_path pointing to a local ESM-2 directory")
    local_path = os.path.abspath(os.path.expanduser(str(local_path)))
    cached = _ESM2_REFERENCE_CACHE.get(local_path)
    if cached is not None:
        return cached
    if not os.path.isdir(local_path):
        raise FileNotFoundError(f"ESM-2 model directory not found: {local_path}")

    from transformers import EsmForMaskedLM, EsmTokenizer

    print(f"[init_aa] Loading ESM2 model from local path {local_path} ...")
    tokenizer = EsmTokenizer.from_pretrained(local_path)
    esm_model = EsmForMaskedLM.from_pretrained(local_path)
    embedding_weight = esm_model.get_input_embeddings().weight.detach().cpu().clone()
    payload = {
        'embedding_weight': embedding_weight,
        'token_to_id': dict(tokenizer.get_vocab()),
        'embedding_dim': int(embedding_weight.shape[1]),
    }
    _ESM2_REFERENCE_CACHE[local_path] = payload
    print(f"[init_aa] ESM2 model loaded successfully; embedding dim={payload['embedding_dim']}")
    del esm_model
    del tokenizer
    return payload

def _build_esm2_projection(esm_dim: int, hidden_size: int) -> torch.nn.Linear:
    projection = torch.nn.Linear(esm_dim, hidden_size, bias=False)
    with torch.no_grad():
        if hidden_size <= esm_dim:
            torch.nn.init.orthogonal_(projection.weight)
        else:
            torch.nn.init.xavier_uniform_(projection.weight)
    return projection

def build_aa_esm2_matrix(
    aa_vocab: Dict[str, int],
    esm2_payload: Dict[str, Any],
    projection: torch.nn.Linear,
) -> torch.Tensor:
    """Initialise the AA embedding matrix from ESM-2 token embeddings, projected to the current hidden_size."""
    embedding_weight = esm2_payload['embedding_weight']
    token_to_id = esm2_payload['token_to_id']
    num_tokens = len(aa_vocab)
    raw_features = torch.zeros(num_tokens, int(embedding_weight.shape[1]))

    for token, idx in aa_vocab.items():
        esm2_token = _map_aa_vocab_token_to_esm2_token(token)
        if esm2_token is None:
            continue
        token_id = token_to_id.get(esm2_token)
        if token_id is None:
            continue
        raw_features[idx] = embedding_weight[int(token_id)]

    with torch.no_grad():
        initialized = projection(raw_features)
    return initialized

def _compute_gene_disruption_score(events: List[Dict[str, Any]]) -> float:
    """Compute the gene disruption score (no data leakage: depends only on event type and AA substitution conservation).

    Scoring scheme:
      0.0 = WT (no event, or synonymous only)
      0.2 = synonymous mutation
      0.5 = noncoding SNP / promoter
      0.6-0.8 = missense (weighted by BLOSUM conservation)
      0.85 = in-frame indel
      1.0 = frameshift / nonsense / start lost / stop lost
    """
    if not events:
        return 0.0

    max_score = 0.0
    has_syn = False
    for ev in events:
        if not isinstance(ev, dict):
            continue
        et = str(ev.get('event_type', 'wt')).strip().lower()
        if et == 'wt':
            continue

        if et == 'synonymous':
            has_syn = True
            continue
        elif et in ('noncoding_snp', 'noncoding_indel'):
            max_score = max(max_score, 0.5)
        elif et == 'missense':
            # Weighted by BLOSUM conservation
            aa_ref = str(ev.get('aa_ref_token', ''))
            aa_alt = str(ev.get('aa_alt_token', ''))
            blosum_c = _get_aa_property(aa_ref, 4)  # dim 4 = BLOSUM conservation
            score = 0.8 - 0.3 * blosum_c  # high conservation -> low score, low conservation -> high score
            max_score = max(max_score, max(0.55, min(0.85, score)))
        elif et == 'inframe_indel':
            max_score = max(max_score, 0.85)
        elif et in ('frameshift', 'nonsense'):
            max_score = 1.0
            break  # LoF is the most severe class; no need to continue
        elif et in ('start_lost', 'stop_lost'):
            max_score = max(max_score, 1.0)
        # other_coding, other_noncoding, etc.
        else:
            max_score = max(max_score, 0.5)

    if max_score == 0.0 and has_syn:
        return 0.2
    return max_score

"""TBGF Configuration: constants, token vocabularies, genome parameters, utilities."""
import os, re, time, math, json, glob, importlib.util, random
from typing import List, Dict, Any, Tuple, Optional, Set
from pathlib import Path
from collections import defaultdict
import numpy as np
import pandas as pd
import torch
from sklearn.model_selection import train_test_split
from sklearn.metrics import (accuracy_score, precision_score, recall_score,
                              f1_score, roc_auc_score, confusion_matrix)
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import torch.nn.functional as F

# ── Explicitly export all public names, including underscore-prefixed helpers ──
__all__ = [
    'SEED', 'GENOME_LENGTH', 'GENE_REL_MIN', 'GENE_REL_MAX', 'GENE_REL_RANGE',
    'GENE_REL_ANCHORS', 'NUM_LOF_TYPES', 'LOF_SITE_PREFIX', 'AA_PROPERTY_DIM',
    'EVENT_TOKEN_VOCAB', 'ALL_EVENT_TOKEN_IDS', '_EVENT_TYPE_TO_TOKEN_ID',
    'SPECIAL_POSITION_ID', 'RESULT_TO_CLASS_ABBR', 'CLASS_TO_RESULT_ABBR',
    'DEFAULT_DATA_ROOT', 'drug_genegrid_file', 'data_dir', '_AA_1TO3', '_AA_3TO1',
    'LOF_EVENT_TYPE_TO_ID', 'LOF_PRIORITY',
    'set_global_seed', 'resolve_device', 'parse_3digit_code', 'slugify',
    'canonicalize_genegrid_name', 'read_phenotype_csv',
    'event_type_to_event_token_id', 'resolve_experiment_variant',
    'build_experiment_paths',
    '_tqdm_disable_for_logging', '_format_seconds', '_format_main_epoch_metrics',
    '_safe_is_wt_event', '_to_bool', '_can_stratify', '_parse_mic_value',
    'load_mic_data',
]


# ── Default data paths (override at runtime with --data_root) ──
DEFAULT_DATA_ROOT = str(Path(__file__).resolve().parents[2] / "data")
drug_genegrid_file = DEFAULT_DATA_ROOT + "/drug_genegrid_ext_completed.csv"
data_dir = DEFAULT_DATA_ROOT + "/final_processed_input/samples"

LOF_EVENT_TYPE_TO_ID: Dict[str, int] = {
    'nonsense': 1,
    'stop_gained': 1,
    'frameshift': 2,
    'start_lost': 3,
    'stop_lost': 4,
}
LOF_PRIORITY: Tuple[int, ...] = (1, 2, 3, 4)

def _tqdm_disable_for_logging() -> bool:
    """Decide whether tqdm bars should be disabled.

    Priority:
    1) DR_DISABLE_TQDM=1/true/yes/on  -> disable
    2) DR_DISABLE_TQDM=0/false/no/off -> enable
    3) auto: disable when stderr is not a TTY (e.g., redirected to log file)
    """
    env = os.environ.get('DR_DISABLE_TQDM', '').strip().lower()
    if env in {'1', 'true', 'yes', 'on'}:
        return True
    if env in {'0', 'false', 'no', 'off'}:
        return False
    return not os.isatty(2)

def _format_seconds(seconds: float) -> str:
    seconds = max(0.0, float(seconds))
    total = int(round(seconds))
    hours = total // 3600
    minutes = (total % 3600) // 60
    secs = total % 60
    return f"{hours:02d}:{minutes:02d}:{secs:02d}"

def _format_main_epoch_metrics(
    loss: Optional[float],
    auroc: Optional[float],
    acc: Optional[float],
    f1: Optional[float],
) -> str:
    def _fmt(v: Optional[float]) -> str:
        if v is None:
            return "N/A"
        try:
            v_float = float(v)
        except Exception:
            return "N/A"
        return f"{v_float:.4f}" if np.isfinite(v_float) else "N/A"

    return (
        f"Loss={_fmt(loss)}; "
        f"AUROC={_fmt(auroc)}; "
        f"Acc={_fmt(acc)}; "
        f"F1={_fmt(f1)}"
    )

def _safe_is_wt_event(event: Any) -> bool:
    if not isinstance(event, dict):
        return False
    event_type = str(event.get('event_type', '')).strip().lower()
    if event_type == 'wt':
        return True
    mutation_label = str(
        event.get('mutation_type_label')
        or event.get('mutation_label')
        or event.get('label')
        or ''
    ).strip().upper()
    if mutation_label in {'WT', 'REF', '.', '[WT]'}:
        return True
    nt_token = str(event.get('nt_signature_token') or '').strip().upper()
    if nt_token in {'WT', 'REF', '.', '[WT]'}:
        return True
    aa_ref_token = str(event.get('aa_ref_token') or '').strip().upper()
    if aa_ref_token in {'WT', '[WT]'}:
        return True
    return False

_MIC_DRUG_MAP: Dict[str, str] = {
    'AMK': 'AMK', 'BDQ': 'BDQ', 'CFZ': 'CFZ', 'DLM': 'DLM',
    'EMB': 'EMB', 'ETO': 'ETO', 'INH': 'INH', 'KAN': 'KAN',
    'LFX': 'LEV',  # final data use LFX; MIC data use LEV
    'LZD': 'LZD', 'MFX': 'MFX', 'RIF': 'RIF',
}

def _parse_mic_value(raw: Any) -> Optional[float]:
    """Parse MIC string to numeric value (e.g. '<=0.25' → 0.25, '>8' → 16.0)."""
    if raw is None or pd.isna(raw):
        return None
    s = str(raw).strip()
    if not s or s.upper() in {'NA', 'NONE', ''}:
        return None
    # Handle inequality prefixes
    multiplier = 1.0
    if s.startswith('<='):
        multiplier = 1.0
        s = s[2:]
    elif s.startswith('≥') or s.startswith('>='):
        multiplier = 1.0
        s = s[2:]
    elif s.startswith('>'):
        multiplier = 2.0  # conservative: treat >X as 2X
        s = s[1:]
    elif s.startswith('<'): 
        multiplier = 0.5
        s = s[1:]
    try:
        return float(s) * multiplier
    except (ValueError, TypeError):
        return None

def load_mic_data(mic_csv_path: str) -> Dict[str, Dict[str, Any]]:
    """Load MIC data and return lookup: strain_id → {drug: {mic_value, quality, binary}}."""
    path = Path(mic_csv_path)
    if not path.is_file():
        raise FileNotFoundError(f"MIC data not found at {path}")
    mic_df = pd.read_csv(path, dtype=str)
    lookup: Dict[str, Dict[str, Any]] = {}
    for _, row in mic_df.iterrows():
        strain_id = str(row['ENA_RUN']).strip()
        if not strain_id:
            continue
        drug_info: Dict[str, Any] = {}
        for final_drug, mic_prefix in _MIC_DRUG_MAP.items():
            mic_val_raw = row.get(f'{mic_prefix}_MIC')
            quality_raw = row.get(f'{mic_prefix}_PHENOTYPE_QUALITY')
            if quality_raw is None and mic_prefix == 'MFX':
                quality_raw = row.get('MXF_PHENOTYPE_QUALITY')
            binary_raw = row.get(f'{mic_prefix}_BINARY_PHENOTYPE')
            
            mic_val = _parse_mic_value(mic_val_raw)
            quality = str(quality_raw).strip().upper() if pd.notna(quality_raw) else ''
            binary = str(binary_raw).strip().upper() if pd.notna(binary_raw) else ''
            
            drug_info[final_drug] = {
                'mic_value': mic_val,
                'mic_quality': quality,
                'mic_binary': binary,
            }
        lookup[strain_id] = drug_info
    return lookup

def _to_bool(value: Any) -> bool:
    text = str(value).strip().lower()
    return text in {'1', 'true', 'yes', 'y', 'on'}

def _can_stratify(labels: List[int]) -> bool:
    if not labels:
        return False
    values, counts = np.unique(labels, return_counts=True)
    return len(values) > 1 and np.min(counts) >= 2

SEED = 42

GENOME_LENGTH = 4411532  # H37Rv reference genome length, used to normalise absolute position encoding

GENE_REL_MIN = -500

GENE_REL_MAX = 5000

GENE_REL_RANGE = GENE_REL_MAX - GENE_REL_MIN  # 5500 bp

GENE_REL_ANCHORS = 512  # number of within-gene RBF anchors (resolution ≈ 10.7 bp per anchor)

def set_global_seed(seed: int = 42) -> None:
    """Set global random seeds for reproducibility."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False

def resolve_device(requested_gpu: Optional[int]) -> torch.device:
    if requested_gpu is None:
        requested_gpu = 0
    if requested_gpu >= 0:
        if torch.cuda.is_available():
            num_devices = torch.cuda.device_count()
            if requested_gpu < num_devices:
                torch.cuda.set_device(requested_gpu)
                print(f"[info] Using CUDA device {requested_gpu} / {num_devices}")
                return torch.device(f'cuda:{requested_gpu}')
            print(f"[warn] Requested CUDA device {requested_gpu} but only {num_devices} devices detected; falling back to CPU")
        else:
            print("[warn] CUDA not available; falling back to CPU")
    else:
        print("[info] Forcing CPU execution via --use_gpu")
    return torch.device('cpu')

def parse_3digit_code(code):
    """Parse a three-digit mutation code."""
    mutation_type = code // 100
    in_coding_region = (code // 10) % 10
    is_synonymous = code % 10
    return mutation_type, in_coding_region, is_synonymous

def slugify(text: str) -> str:
    cleaned = re.sub(r"[^A-Za-z0-9_-]+", "_", str(text))
    cleaned = cleaned.strip("_")
    return cleaned or "unknown"

NUM_LOF_TYPES = 5  # site-level LOF types: 0 none, 1 stop_gained, 2 frameshift, 3 start_lost, 4 stop_lost

LOF_SITE_PREFIX = "LOF_SITE"

_AA_1TO3 = {'A': 'Ala', 'R': 'Arg', 'N': 'Asn', 'D': 'Asp', 'C': 'Cys',
            'Q': 'Gln', 'E': 'Glu', 'G': 'Gly', 'H': 'His', 'I': 'Ile',
            'L': 'Leu', 'K': 'Lys', 'M': 'Met', 'F': 'Phe', 'P': 'Pro',
            'S': 'Ser', 'T': 'Thr', 'W': 'Trp', 'Y': 'Tyr', 'V': 'Val'}

_AA_3TO1 = {v: k for k, v in _AA_1TO3.items()}

AA_PROPERTY_DIM = 5  # hydrophobicity (KD), MW/100, pI, flexibility (Flex), BLOSUM62

def canonicalize_genegrid_name(name: Optional[str]) -> str:
    """Normalize composite GeneGrid names so ordering (e.g., A-B vs B-A) is consistent."""
    if name is None:
        return ""
    cleaned = str(name).strip()
    if not cleaned:
        return cleaned
    parts = [part.strip() for part in cleaned.split('-') if part.strip()]
    if len(parts) <= 1:
        return cleaned
    normalized_parts = sorted(parts, key=lambda p: p.lower())
    return '-'.join(normalized_parts)

def read_phenotype_csv(csv_path: str) -> pd.DataFrame:
    """Read phenotype CSV in a stable way across mixed-type columns.

    low_memory=False avoids chunk-wise dtype inference that can emit mixed-type warnings.
    """
    return pd.read_csv(
        csv_path,
        low_memory=False,
        encoding='utf-8-sig',
        encoding_errors='replace',
    )

EVENT_TOKEN_VOCAB = {
    'PAD': 0,
    'CLS': 1,
    'GENE': 2,
    'GENE_START': 3,
    'GENE_END': 4,
    'WT': 5,
    # Multi-level event tokens (by biological severity tier)
    'EVENT_LOF': 6,         # LOF: nonsense, frameshift, start_lost, stop_lost
    'EVENT_NONSYN': 7,      # Non-synonymous: missense, inframe_indel
    'EVENT_SYN': 8,         # Synonymous
    'EVENT_NONCODING': 9,   # Non-coding: noncoding_snp, noncoding_indel
    'EVENT_OTHER': 10,      # Other: other_coding, other_noncoding
    'EOS': 11,
}

ALL_EVENT_TOKEN_IDS = {
    EVENT_TOKEN_VOCAB['EVENT_LOF'],
    EVENT_TOKEN_VOCAB['EVENT_NONSYN'],
    EVENT_TOKEN_VOCAB['EVENT_SYN'],
    EVENT_TOKEN_VOCAB['EVENT_NONCODING'],
    EVENT_TOKEN_VOCAB['EVENT_OTHER'],
}

_EVENT_TYPE_TO_TOKEN_ID = {
    # LOF tier (strongest biological signal)
    'nonsense': EVENT_TOKEN_VOCAB['EVENT_LOF'],
    'stop_gained': EVENT_TOKEN_VOCAB['EVENT_LOF'],
    'frameshift': EVENT_TOKEN_VOCAB['EVENT_LOF'],
    'start_lost': EVENT_TOKEN_VOCAB['EVENT_LOF'],
    'stop_lost': EVENT_TOKEN_VOCAB['EVENT_LOF'],
    # Non-synonymous tier
    'missense': EVENT_TOKEN_VOCAB['EVENT_NONSYN'],
    'inframe_indel': EVENT_TOKEN_VOCAB['EVENT_NONSYN'],
    # Synonymous tier
    'synonymous': EVENT_TOKEN_VOCAB['EVENT_SYN'],
    # Non-coding tier
    'noncoding_snp': EVENT_TOKEN_VOCAB['EVENT_NONCODING'],
    'noncoding_indel': EVENT_TOKEN_VOCAB['EVENT_NONCODING'],
    # Other tier
    'other_coding': EVENT_TOKEN_VOCAB['EVENT_OTHER'],
    'other_noncoding': EVENT_TOKEN_VOCAB['EVENT_OTHER'],
}

def event_type_to_event_token_id(event_type: str) -> int:
    """Map an event_type string to the appropriate multi-level event token ID.

    Falls back to EVENT_OTHER for unrecognized types.
    """
    et = str(event_type).strip().lower()
    if not et:
        return EVENT_TOKEN_VOCAB['EVENT_OTHER']
    return _EVENT_TYPE_TO_TOKEN_ID.get(et, EVENT_TOKEN_VOCAB['EVENT_OTHER'])

SPECIAL_POSITION_ID = 0

RESULT_TO_CLASS_ABBR = {
    'RFP': 'RIF',  # Rifampicin
    'KM': 'KAN',   # Kanamycin
}

CLASS_TO_RESULT_ABBR = {v: k for k, v in RESULT_TO_CLASS_ABBR.items()}

def resolve_experiment_variant() -> str:
    return ''

def build_experiment_paths(base_dir: str, variant: str) -> Dict[str, Path]:
    root = Path(base_dir) / variant
    return {
        'root': root,
        'model_weights': root / 'model_weights',
        'analysis_data': root / 'analysis_data',
        'training_curves': root / 'training_curves',
        'split_records': root / 'split_records',
        'metrics': root / 'metrics',
    }

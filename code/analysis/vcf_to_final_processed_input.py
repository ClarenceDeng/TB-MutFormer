#!/usr/bin/env python3
from __future__ import annotations

import argparse
import ast
import json
import math
import re
import sys
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Sequence, Tuple, Any

# Type aliases for optional annotations used in helper functions
VariantNorm = Any
Transcript = Any

import pandas as pd

PACKAGE_ROOT = Path(__file__).resolve().parents[2]
for _p in (PACKAGE_ROOT / "code" / "tbmutformer", PACKAGE_ROOT / "code" / "analysis"):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

from transcript_mapping import (
    TranscriptIndex,
    annotate_variant_cp,
    build_tx_index,
    gpos_to_cpos,
    normalize_vcf_like,
    revcomp,
    get_cds_seq,
    translate_codon,
)


SEQID = "NC_000962.3"

_SEQID_ALIAS_GROUPS = (
    {"NC_000962.3", "chr1", "1"},
)

AA_3TO1 = {
    "Ala": "A",
    "Arg": "R",
    "Asn": "N",
    "Asp": "D",
    "Cys": "C",
    "Gln": "Q",
    "Glu": "E",
    "Gly": "G",
    "His": "H",
    "Ile": "I",
    "Leu": "L",
    "Lys": "K",
    "Met": "M",
    "Phe": "F",
    "Pro": "P",
    "Ser": "S",
    "Thr": "T",
    "Trp": "W",
    "Tyr": "Y",
    "Val": "V",
    "Ter": "*",
}

AA_1TO3 = {v: k for k, v in AA_3TO1.items()}

NUC_VOCAB_TOKENS = {
    "A": "A",
    "C": "C",
    "G": "G",
    "T": "T",
    "[NONCODING]": "[NONCODING]",
    "[FS]": "[FS]",
    "[INDEL]": "[INDEL]",
    "[START_LOST]": "[START_LOST]",
    "[STOP_LOST]": "[STOP_LOST]",
    "[SYN]": "[SYN]",
    "[WT]": "[WT]",
    "[UNK]": "[UNK]",
}

MUTATION_TYPE_VOCAB = {
    0: "REF",
    1: "INS",
    2: "DEL",
    3: "A2G",
    4: "G2A",
    5: "T2C",
    6: "C2T",
    7: "A2C",
    8: "C2A",
    9: "A2T",
    10: "T2A",
    11: "G2C",
    12: "C2G",
    13: "G2T",
    14: "T2G",
}

SUBSTITUTION_MAP = {
    "A2G": ("A", "G"),
    "G2A": ("G", "A"),
    "T2C": ("T", "C"),
    "C2T": ("C", "T"),
    "A2C": ("A", "C"),
    "C2A": ("C", "A"),
    "A2T": ("A", "T"),
    "T2A": ("T", "A"),
    "G2C": ("G", "C"),
    "C2G": ("C", "G"),
    "G2T": ("G", "T"),
    "T2G": ("T", "G"),
}


@dataclass(frozen=True)
class GeneRegion:
    gene_name: str
    gene_candidates: Tuple[str, ...]
    gff_name: str
    strand: str
    gff_start: int
    gff_end: int
    expanded_start: int
    expanded_end: int
    is_rna: bool
    upstream_bp: int
    downstream_bp: int

    def contains(self, pos: int, genome_len: Optional[int] = None) -> bool:
        if self.expanded_start <= self.expanded_end:
            return self.expanded_start <= pos <= self.expanded_end
        return pos >= self.expanded_start or pos <= self.expanded_end


def read_csv_with_encoding_fallback(path: str, **kwargs) -> pd.DataFrame:
    encodings = ("utf-8-sig", "utf-8", "gb18030", "gbk", "latin1")
    last_error = None
    for enc in encodings:
        try:
            return pd.read_csv(path, encoding=enc, **kwargs)
        except UnicodeDecodeError as exc:
            last_error = exc
    if last_error is not None:
        raise last_error
    return pd.read_csv(path, **kwargs)


def load_reference_sequence(path: Path) -> str:
    seq_parts: List[str] = []
    with path.open("r", encoding="utf-8", errors="ignore") as f:
        for line in f:
            if line.startswith(">"):
                continue
            seq_parts.append(line.strip())
    seq = "".join(seq_parts).upper()
    if not seq:
        raise ValueError(f"empty reference sequence: {path}")
    return seq


def parse_gff_attributes(attr: str) -> Dict[str, str]:
    out: Dict[str, str] = {}
    for part in str(attr or "").split(";"):
        if "=" not in part:
            continue
        key, value = part.split("=", 1)
        out[key.strip().lower()] = value.strip()
    return out


def parse_gene_list(value: object) -> List[str]:
    text = str(value or "").strip()
    if not text:
        return []
    try:
        parsed = ast.literal_eval(text)
        if isinstance(parsed, (list, tuple, set)):
            return [str(x).strip() for x in parsed if str(x).strip()]
        if isinstance(parsed, str):
            return [parsed.strip()] if parsed.strip() else []
    except Exception:
        pass
    parts = [p.strip().strip("[]'") for p in text.split(",")]
    return [p for p in parts if p]


def normalize_token(value: object) -> str:
    return re.sub(r"[^a-z0-9]+", "", str(value or "").strip().lower())


def load_gff_gene_meta(gff_path: Path) -> Dict[str, Dict[str, object]]:
    meta: Dict[str, Dict[str, object]] = {}
    with gff_path.open("r", encoding="utf-8", errors="ignore") as f:
        for raw in f:
            line = raw.strip()
            if not line or line.startswith("#"):
                continue
            parts = line.split("\t")
            if len(parts) < 9:
                continue
            feature = parts[2].strip()
            if feature not in {"gene", "rRNA", "tRNA", "ncRNA", "tmRNA", "sRNA", "misc_RNA", "CDS"}:
                continue
            try:
                start = int(parts[3])
                end = int(parts[4])
            except Exception:
                continue
            strand = parts[6].strip() if parts[6].strip() in {"+", "-"} else "+"
            attrs = parse_gff_attributes(parts[8])
            gene_biotype = str(attrs.get("gene_biotype", "")).lower()
            gbkey = str(attrs.get("gbkey", "")).lower()
            is_rna = feature.lower() in {"rrna", "trna", "ncrna", "tmrna", "srna", "misc_rna"} or "rna" in gene_biotype or gbkey in {"rrna", "trna", "ncrna", "tmrna", "srna"}
            names = []
            for key in ("gene", "name", "locus_tag"):
                v = attrs.get(key)
                if v:
                    names.append(v)
            for name in names:
                cleaned = str(name).strip()
                if not cleaned:
                    continue
                meta.setdefault(cleaned, {
                    "start": start,
                    "end": end,
                    "strand": strand,
                    "is_rna": bool(is_rna),
                    "feature": feature,
                })
                meta.setdefault(cleaned.lower(), meta[cleaned])
                meta.setdefault(normalize_token(cleaned), meta[cleaned])
    return meta


def find_gff_record(candidates: Sequence[str], meta: Dict[str, Dict[str, object]]) -> Optional[Tuple[str, Dict[str, object]]]:
    for cand in candidates:
        c = str(cand or "").strip()
        if not c:
            continue
        for key in (c, c.lower(), normalize_token(c)):
            rec = meta.get(key)
            if rec:
                return c, rec
    return None


def compute_expansion(row_start: int, row_end: int, gff_start: int, gff_end: int, strand: str) -> Tuple[int, int, str, str]:
    if strand == "+":
        upstream_bp = max(0, gff_start - row_start)
        downstream_bp = max(0, row_end - gff_end)
    else:
        upstream_bp = max(0, row_end - gff_end)
        downstream_bp = max(0, gff_start - row_start)
    return upstream_bp, downstream_bp, f"-{upstream_bp}bp", f"+{downstream_bp}bp"


def load_genegrid_regions(genegrid_path: Path, gff_meta: Dict[str, Dict[str, object]]) -> pd.DataFrame:
    df = read_csv_with_encoding_fallback(str(genegrid_path))
    if "GenGrid" not in df.columns:
        raise ValueError("drug_genegrid.csv missing GenGrid column")
    if "start" not in df.columns or "end" not in df.columns:
        raise ValueError("drug_genegrid.csv missing start/end columns")

    df = df.copy()
    df["start"] = pd.to_numeric(df["start"], errors="coerce").astype("Int64")
    df["end"] = pd.to_numeric(df["end"], errors="coerce").astype("Int64")
    df["gene_candidates"] = df.get("Gene(s)", pd.Series(["[]"] * len(df))).apply(parse_gene_list)
    df["resolved_gff_gene"] = None
    df["gff_start"] = pd.NA
    df["gff_end"] = pd.NA
    df["gff_strand"] = ""
    df["gene_biotype"] = ""
    df["is_rna"] = False
    df["upstream_bp"] = pd.NA
    df["downstream_bp"] = pd.NA
    df["upstream_extend_label"] = ""
    df["downstream_extend_label"] = ""

    for idx, row in df.iterrows():
        genegrid = str(row.get("GenGrid") or "").strip()
        row_start = int(row["start"])
        row_end = int(row["end"])

        # Collect GFF records for all candidate genes (deduplicated)
        candidates = [genegrid] + row.get("gene_candidates", [])
        seen_genes: set = set()
        all_gff_records: List[Tuple[str, Dict[str, object]]] = []
        for cand in candidates:
            c = str(cand or "").strip()
            if not c or c.lower() in seen_genes:
                continue
            seen_genes.add(c.lower())
            for key in (c, c.lower(), normalize_token(c)):
                rec = gff_meta.get(key)
                if rec:
                    all_gff_records.append((c, rec))
                    break

        if not all_gff_records:
            continue

        # For a GeneGrid that aggregates several genes, use the span covering all matched GFF genes
        combined_gff_start = min(int(rec["start"]) for _, rec in all_gff_records)
        combined_gff_end = max(int(rec["end"]) for _, rec in all_gff_records)
        # The first gene's strand and biotype represent the group
        first_name, first_rec = all_gff_records[0]
        strand = str(first_rec.get("strand") or "+")
        is_rna = bool(first_rec.get("is_rna"))

        upstream_bp, downstream_bp, upstream_label, downstream_label = compute_expansion(
            row_start, row_end, combined_gff_start, combined_gff_end, strand,
        )

        gff_names = "+".join(name for name, _ in all_gff_records)
        df.at[idx, "resolved_gff_gene"] = gff_names
        df.at[idx, "gff_start"] = combined_gff_start
        df.at[idx, "gff_end"] = combined_gff_end
        df.at[idx, "gff_strand"] = strand
        df.at[idx, "gene_biotype"] = "rRNA" if is_rna else "CDS"
        df.at[idx, "is_rna"] = bool(is_rna)
        df.at[idx, "upstream_bp"] = upstream_bp
        df.at[idx, "downstream_bp"] = downstream_bp
        df.at[idx, "upstream_extend_label"] = upstream_label
        df.at[idx, "downstream_extend_label"] = downstream_label

    return df


def load_feature_vocabs(path: Path) -> Dict[str, Dict[str, int]]:
    with path.open("r", encoding="utf-8") as f:
        return json.load(f)


def build_feature_vocabs_from_code() -> Dict[str, Dict[str, int]]:
    aa_base_tokens = sorted([token for token in AA_3TO1.keys() if token != "Ter"])
    aa_ref_tokens = ["[PAD]", "[UNK]"] + aa_base_tokens + ["[FS]", "[INDEL]", "[NONCODING]", "[START_LOST]", "[STOP_LOST]", "[SYN]", "[WT]"]
    aa_alt_tokens = ["[PAD]", "[UNK]"] + aa_base_tokens + ["Ter", "[FS]", "[INDEL]", "[NONCODING]", "[START_LOST]", "[STOP_LOST]", "[SYN]", "[WT]"]
    event_type_tokens = [
        "frameshift",
        "inframe_indel",
        "missense",
        "noncoding_indel",
        "noncoding_snp",
        "nonsense",
        "other_coding",
        "other_noncoding",
        "start_lost",
        "stop_lost",
        "synonymous",
        "wt",
        "stop_gained",
    ]
    nt_signature_tokens = ["[PAD]", "UNK"] + sorted(SUBSTITUTION_MAP.keys()) + ["DEL", "INS", "REF"]
    return {
        "aa_ref_vocab": {token: idx for idx, token in enumerate(aa_ref_tokens)},
        "aa_alt_vocab": {token: idx for idx, token in enumerate(aa_alt_tokens)},
        "event_type_vocab": {token: idx for idx, token in enumerate(event_type_tokens)},
        "nt_signature_vocab": {token: idx for idx, token in enumerate(nt_signature_tokens)},
    }


def ensure_feature_vocabs(feature_vocabs: Dict[str, Dict[str, int]]) -> Dict[str, Dict[str, int]]:
    base = feature_vocabs if feature_vocabs else build_feature_vocabs_from_code()
    out = json.loads(json.dumps(base))
    event_type_vocab = dict(out.get("event_type_vocab", {}))
    next_id = max(event_type_vocab.values(), default=-1) + 1
    for token in ("start_lost", "stop_lost", "stop_gained"):
        if token not in event_type_vocab:
            event_type_vocab[token] = next_id
            next_id += 1
    out["event_type_vocab"] = event_type_vocab
    return out


def write_feature_vocabs(out_dir: Path, feature_vocabs: Dict[str, Dict[str, int]]) -> None:
    with (out_dir / "feature_vocabs.json").open("w", encoding="utf-8") as f:
        json.dump(feature_vocabs, f, ensure_ascii=True, indent=2)


def seqid_aliases(seqid: str) -> List[str]:
    token = str(seqid or "").strip()
    if not token:
        return []
    for group in _SEQID_ALIAS_GROUPS:
        if token in group:
            return sorted(group)
    return [token]


def detect_gff_seqids(gff_path: Path, *, feature_types: Sequence[str] = ("CDS",)) -> List[str]:
    feature_type_set = {str(x).strip() for x in feature_types if str(x).strip()}
    seqids: List[str] = []
    seen = set()
    with gff_path.open("r", encoding="utf-8", errors="ignore") as f:
        for raw in f:
            line = raw.strip()
            if not line or line.startswith("#"):
                continue
            parts = line.split("\t")
            if len(parts) < 3:
                continue
            if parts[2].strip() not in feature_type_set:
                continue
            seqid = parts[0].strip()
            if seqid and seqid not in seen:
                seen.add(seqid)
                seqids.append(seqid)
    return seqids


def detect_vcf_seqids(vcf_files: Sequence[Path], *, max_files: int = 5) -> List[str]:
    seqids: List[str] = []
    seen = set()
    for vf in list(vcf_files)[: max(1, int(max_files))]:
        with vf.open("r", encoding="utf-8", errors="ignore") as f:
            for raw in f:
                if raw.startswith("#"):
                    continue
                parts = raw.rstrip("\n").split("\t")
                if not parts:
                    continue
                seqid = parts[0].strip()
                if seqid and seqid not in seen:
                    seen.add(seqid)
                    seqids.append(seqid)
                break
    return seqids


def resolve_reference_seqids(
    *,
    gff_path: Path,
    vcf_files: Sequence[Path],
    preferred_seqid: str,
) -> Tuple[str, List[str], List[str]]:
    gff_seqids = detect_gff_seqids(gff_path)
    if not gff_seqids:
        raise ValueError(f"Could not detect a CDS seqid in GFF: {gff_path}")

    observed_vcf_seqids = detect_vcf_seqids(vcf_files)
    if not observed_vcf_seqids:
        observed_vcf_seqids = seqid_aliases(preferred_seqid) or [preferred_seqid]

    preferred_alias_set = set(seqid_aliases(preferred_seqid))
    gff_seqid = next((sid for sid in gff_seqids if sid in preferred_alias_set), gff_seqids[0])

    alias_set = set(seqid_aliases(gff_seqid))
    accepted_vcf_seqids = [sid for sid in observed_vcf_seqids if sid in alias_set]
    if not accepted_vcf_seqids:
        accepted_vcf_seqids = observed_vcf_seqids[:]

    return gff_seqid, sorted(set(accepted_vcf_seqids)), observed_vcf_seqids


def _parse_af_token(value: object) -> Optional[float]:
    text = str(value or "").strip()
    if not text or text == ".":
        return None
    try:
        if text.endswith("%"):
            af = float(text.rstrip("%")) / 100.0
        else:
            af = float(text)
            if af > 1.0:
                af = af / 100.0
    except Exception:
        return None
    if not math.isfinite(af):
        return None
    return max(0.0, min(1.0, float(af)))


def _parse_af_series(value: object) -> List[Optional[float]]:
    text = str(value or "").strip()
    if not text:
        return []
    return [_parse_af_token(token) for token in text.split(",")]


def read_vcf_records(
    vcf_path: Path,
    *,
    accepted_seqids: Optional[Sequence[str]] = None,
    require_pass_filter: bool = True,
    snv_af_threshold: float = 0.0,
) -> List[Dict[str, object]]:
    records: List[Dict[str, object]] = []
    allowed_seqids = {str(x).strip() for x in (accepted_seqids or []) if str(x).strip()}
    with vcf_path.open("r", encoding="utf-8", errors="ignore") as f:
        for raw in f:
            if raw.startswith("#"):
                continue
            parts = raw.rstrip("\n").split("\t")
            if len(parts) < 8:
                continue
            chrom, pos_s, _vid, ref, alt, qual_s, filt, info_s = parts[:8]
            fmt_s = parts[8] if len(parts) > 8 else ""
            sample_s = parts[9] if len(parts) > 9 else ""
            try:
                pos = int(pos_s)
            except Exception:
                continue
            if allowed_seqids and chrom not in allowed_seqids:
                continue
            if require_pass_filter and str(filt).strip() not in {"PASS", "."}:
                continue
            if "<" in alt or ">" in alt:
                continue

            info: Dict[str, str] = {}
            for item in info_s.split(";"):
                if "=" in item:
                    k, v = item.split("=", 1)
                    info[k] = v
                elif item:
                    info[item] = "True"

            # Prefer DP from FORMAT, fallback to INFO DP
            dp = None
            gt = None
            ad = None
            fmt_sample_map: Dict[str, str] = {}
            if fmt_s and sample_s:
                fmt_keys = fmt_s.split(":")
                vals = sample_s.split(":")
                fmt_sample_map = {k: v for k, v in zip(fmt_keys, vals)}
                gt = fmt_sample_map.get("GT")
                ad = fmt_sample_map.get("AD")
                # DP may appear in FORMAT (DP or SDP)
                dp_str = fmt_sample_map.get("DP") or fmt_sample_map.get("SDP")
                if dp_str is not None and dp_str != "":
                    try:
                        dp = int(float(dp_str))
                    except Exception:
                        dp = None

            if dp is None:
                try:
                    dp = int(float(info.get("DP", 0) or 0))
                except Exception:
                    dp = 0

            # Determine allele frequency: FORMAT:FREQ > INFO:AF > INFO:FREQ > FORMAT:AD > INFO:DP4
            af = None
            af_source = "UNKNOWN"
            af_series_by_alt: Dict[str, Optional[float]] = {}
            af_source_by_alt: Dict[str, str] = {}
            merged_alt_only_sources = {"FORMAT_FREQ", "INFO_DP4"}
            fmt_freq_series = _parse_af_series(fmt_sample_map.get("FREQ")) if fmt_sample_map.get("FREQ") else []
            if fmt_freq_series:
                valid_fmt_freq = [x for x in fmt_freq_series if x is not None]
                if len(fmt_freq_series) == 1 and valid_fmt_freq:
                    af = valid_fmt_freq[0]
                    af_source = "FORMAT_FREQ"
                elif len(alt_candidates := [a.strip().upper() for a in str(alt).split(",") if a.strip()]) == len(fmt_freq_series):
                    for alt_token, alt_af in zip(alt_candidates, fmt_freq_series):
                        if alt_af is not None:
                            af_series_by_alt[alt_token] = alt_af
                            af_source_by_alt[alt_token] = "FORMAT_FREQ"
                    af = next((af_series_by_alt.get(a) for a in alt_candidates if af_series_by_alt.get(a) is not None), None)
                    af_source = "FORMAT_FREQ"
            elif "AF" in info:
                info_af_series = _parse_af_series(info.get("AF"))
                alt_candidates = [a.strip().upper() for a in str(alt).split(",") if a.strip()]
                if len(info_af_series) == 1 and info_af_series[0] is not None:
                    af = info_af_series[0]
                    af_source = "INFO_AF"
                elif len(alt_candidates) == len(info_af_series):
                    for alt_token, alt_af in zip(alt_candidates, info_af_series):
                        if alt_af is not None:
                            af_series_by_alt[alt_token] = alt_af
                            af_source_by_alt[alt_token] = "INFO_AF"
                    af = next((af_series_by_alt.get(a) for a in alt_candidates if af_series_by_alt.get(a) is not None), None)
                    af_source = "INFO_AF"
            elif "FREQ" in info:
                info_freq_series = _parse_af_series(info.get("FREQ"))
                alt_candidates = [a.strip().upper() for a in str(alt).split(",") if a.strip()]
                if len(info_freq_series) == 1 and info_freq_series[0] is not None:
                    af = info_freq_series[0]
                    af_source = "INFO_FREQ"
                elif len(alt_candidates) == len(info_freq_series):
                    for alt_token, alt_af in zip(alt_candidates, info_freq_series):
                        if alt_af is not None:
                            af_series_by_alt[alt_token] = alt_af
                            af_source_by_alt[alt_token] = "INFO_FREQ"
                    af = next((af_series_by_alt.get(a) for a in alt_candidates if af_series_by_alt.get(a) is not None), None)
                    af_source = "INFO_FREQ"

            dp4_values = None
            if "DP4" in info:
                try:
                    dp4_values = [int(float(x)) for x in str(info.get("DP4") or "").split(",")[:4]]
                    if len(dp4_values) != 4:
                        dp4_values = None
                except Exception:
                    dp4_values = None
            alt_candidates = [a.strip().upper() for a in str(alt).split(",") if a.strip()]
            if af is None and dp4_values is not None:
                total_dp4 = sum(dp4_values)
                if total_dp4 > 0:
                    af = float(dp4_values[2] + dp4_values[3]) / float(total_dp4)
                    af_source = "INFO_DP4"

            if (dp or 0) < 10:
                continue

            # Parse optional indel confidence fields from INFO.
            # IMF: indel-supporting read fraction; IDV: supporting read count.
            imf = None
            idv = None
            if "IMF" in info:
                try:
                    imf = float(info.get("IMF") or 0.0)
                except Exception:
                    imf = None
            if "IDV" in info:
                try:
                    idv = int(float(info.get("IDV") or 0))
                except Exception:
                    idv = None

            alt_candidates = [a.strip().upper() for a in str(alt).split(",") if a.strip()]
            if not alt_candidates:
                continue

            ref_depth = None
            alt_depth_by_alt: Dict[str, int] = {}
            if ad:
                try:
                    ad_values = [int(float(x)) for x in str(ad).split(",")]
                    if ad_values:
                        ref_depth = int(ad_values[0])
                    for idx_alt, alt_token in enumerate(alt_candidates):
                        if idx_alt + 1 < len(ad_values):
                            alt_depth_by_alt[alt_token] = int(ad_values[idx_alt + 1])
                except Exception:
                    ref_depth = None
                    alt_depth_by_alt = {}

            gt_alt_indices = []
            if gt:
                for token in re.split(r"[|/]", str(gt)):
                    try:
                        allele_idx = int(token)
                    except Exception:
                        continue
                    if allele_idx > 0:
                        gt_alt_indices.append(allele_idx)
            if gt_alt_indices:
                selected_alts = [alt_candidates[i - 1] for i in gt_alt_indices if 0 < i <= len(alt_candidates)]
            else:
                selected_alts = alt_candidates
            if not selected_alts:
                continue
            if ad and len(alt_candidates) > 1:
                selected_alts = sorted(
                    set(selected_alts),
                    key=lambda a: alt_depth_by_alt.get(a, -1),
                    reverse=True,
                )
            else:
                selected_alts = list(dict.fromkeys(selected_alts))

            for selected_alt in selected_alts:
                selected_af = af_series_by_alt.get(selected_alt)
                selected_af_source = af_source_by_alt.get(selected_alt, "UNKNOWN")
                alt_depth = alt_depth_by_alt.get(selected_alt)
                if selected_af is None and alt_depth is not None:
                    denom = dp if dp and dp > 0 else None
                    if denom is None and ref_depth is not None:
                        denom = ref_depth + sum(alt_depth_by_alt.values())
                    if denom and denom > 0:
                        selected_af = float(alt_depth) / float(denom)
                        selected_af_source = "FORMAT_AD"
                if selected_af is None:
                    if len(alt_candidates) == 1 and af is not None:
                        selected_af = af
                        selected_af_source = af_source
                    elif len(alt_candidates) > 1 and af is not None and af_source not in merged_alt_only_sources:
                        selected_af = af
                        selected_af_source = af_source
                    elif len(alt_candidates) > 1 and af is not None and af_source in merged_alt_only_sources:
                        selected_af = None
                        selected_af_source = "MULTIALT_DP4_UNRESOLVED" if af_source == "INFO_DP4" else f"MULTIALT_{af_source}_UNRESOLVED"
                is_selected_indel = len(ref) != len(selected_alt)
                selected_af_missing = selected_af is None
                if selected_af is not None:
                    selected_af = max(0.0, min(1.0, float(selected_af)))
                if (not is_selected_indel) and snv_af_threshold > 0.0 and selected_af is not None and selected_af < snv_af_threshold:
                    continue
                if is_selected_indel:
                    if imf is None or idv is None:
                        continue
                    if imf < 0.75 or idv < 5:
                        continue
                records.append({
                    "chrom": chrom,
                    "pos": pos,
                    "ref": ref,
                    "alt": selected_alt,
                    "dp": dp,
                    "af": selected_af if selected_af is not None else 0.0,
                    "af_missing": bool(selected_af_missing),
                    "af_source": selected_af_source,
                    "imf": imf if imf is not None else 0.0,
                    "idv": int(idv) if idv is not None else 0,
                    "gt": gt,
                    "qual": qual_s,
                    "filter": filt,
                })
    return records


def format_nt_change(gene_name: str, rel_pos: int, ref: str, alt: str, gene_is_rna: bool) -> str:
    prefix = f"{gene_name}:n." if gene_is_rna else f"{gene_name}:c."
    return f"{prefix}{rel_pos}{ref}>{alt}"


def local_nt_position(pos: int, start: int, end: int, strand: str) -> int:
    if strand == "+":
        return pos - start + 1
    return end - pos + 1


def format_rna_label(gene_name: str, pos: int, ref: str, alt: str, region: GeneRegion) -> str:
    if region.gff_start <= pos <= region.gff_end:
        rel = local_nt_position(pos, region.gff_start, region.gff_end, region.strand)
        return f"{gene_name}:n.{rel}{ref}>{alt}"
    if region.strand == "+":
        if pos < region.gff_start:
            return f"{gene_name}:n.-{region.gff_start - pos}{ref}>{alt}"
        return f"{gene_name}:n.*{pos - region.gff_end}{ref}>{alt}"
    if pos > region.gff_end:
        return f"{gene_name}:n.-{pos - region.gff_end}{ref}>{alt}"
    return f"{gene_name}:n.*{region.gff_start - pos}{ref}>{alt}"


def classify_coding_event(event_kind: str, label: str, inside_cds: bool, ref: str, alt: str) -> str:
    if not inside_cds:
        return "noncoding_indel" if event_kind != "snv" else "noncoding_snp"
    if event_kind != "snv":
        if (len(alt) - len(ref)) % 3 == 0:
            return "inframe_indel"
        return "frameshift"
    if ":p.=" in label or label.endswith("p.="):
        return "synonymous"
    if "Ter" in label or ":p.*" in label or label.endswith("*"):
        return "nonsense"
    if ":p.?" in label:
        return "other_coding"
    return "missense"


def nt_signature(ref: str, alt: str) -> str:
    if len(ref) == 1 and len(alt) == 1:
        return f"{ref}2{alt}"
    if len(ref) < len(alt):
        return "INS"
    if len(ref) > len(alt):
        return "DEL"
    return "UNK"


_DNA_BASES = {"A", "C", "G", "T"}


def _nt_slot_pad_id(feature_vocabs: Dict[str, Dict[str, int]]) -> int:
    vocab = feature_vocabs.get("nt_signature_vocab", {})
    return int(vocab.get("[PAD]", vocab.get("PAD", 0)))


def compute_nt_signature_slots(
    *,
    tx: Optional[Transcript],
    pos: int,
    ref: str,
    alt: str,
    feature_vocabs: Dict[str, Dict[str, int]],
) -> Optional[List[int]]:
    """Codon-position-aware nucleotide-substitution slots.

    Returns a length-3 list of nt_signature vocab ids, one per codon position
    (index 0/1/2 -> codon position 1/2/3). Each substituted base is written into
    the slot matching its position within the codon, so the model's
    ``nt_signature_slot_embedding`` can distinguish codon position 1/2/3 instead
    of collapsing every substitution to the centre slot.

    Handles both single-base substitutions (SNV) and equal-length multi-base
    substitutions (MNV/block substitution): every changed base is mapped to its
    own codon-position slot. Substitution tokens follow the sense-strand /
    coding orientation (matching the WHO-augmented events), so on the minus
    strand bases are reverse-complemented. Returns ``None`` when no coding
    substitution slot can be resolved (indels, non-coding, missing transcript),
    letting callers fall back to the centre-slot convention.
    """
    if tx is None:
        return None
    ref_u = str(ref).upper()
    alt_u = str(alt).upper()
    # Only substitutions carry codon-position identity; indels are length-changing.
    if len(ref_u) != len(alt_u) or len(ref_u) == 0:
        return None

    try:
        var = normalize_vcf_like(pos, ref_u, alt_u)
    except Exception:
        var = None
    if var is not None and getattr(var, "kind", "") in {"snv", "delins"}:
        core_ref = str(var.ref)
        core_alt = str(var.alt)
        core_start = int(var.g_start_1based)
    else:
        # Fall back to the raw (already equal-length) block.
        core_ref = ref_u
        core_alt = alt_u
        core_start = int(pos)

    if len(core_ref) != len(core_alt) or len(core_ref) == 0:
        return None

    vocab = feature_vocabs.get("nt_signature_vocab", {})
    pad_id = _nt_slot_pad_id(feature_vocabs)
    slots = [pad_id, pad_id, pad_id]
    filled = False
    strand = getattr(tx, "strand", "+")
    for i in range(len(core_ref)):
        rb = core_ref[i]
        ab = core_alt[i]
        if rb == ab or rb not in _DNA_BASES or ab not in _DNA_BASES:
            continue
        gp = core_start + i
        cpos = gpos_to_cpos(tx, gp)
        if cpos is None:
            continue
        slot_idx = (int(cpos) - 1) % 3
        # Codon-position tokens use the sense (coding) strand orientation.
        if strand == "-":
            rb_s = revcomp(rb)
            ab_s = revcomp(ab)
        else:
            rb_s, ab_s = rb, ab
        token = f"{rb_s}2{ab_s}"
        tok_id = int(vocab.get(token, vocab.get("UNK", vocab.get("[UNK]", pad_id))))
        slots[slot_idx] = tok_id
        filled = True

    if not filled:
        return None
    return slots


def label_tokens_for_event(event_type: str, label: str, ref: str, alt: str) -> Tuple[str, str]:
    if event_type == "wt":
        return "[WT]", "[WT]"
    if event_type in {"noncoding_snp", "noncoding_indel", "other_noncoding"}:
        return "[NONCODING]", "[NONCODING]"
    if event_type == "synonymous":
        return "[SYN]", "[SYN]"
    if event_type == "frameshift":
        return "[FS]", "[FS]"
    if event_type == "inframe_indel":
        return "[INDEL]", "[INDEL]"
    if event_type == "start_lost":
        return "[START_LOST]", "[START_LOST]"
    if event_type == "stop_lost":
        return "[STOP_LOST]", "[STOP_LOST]"
    if ":p." in label:
        m = re.search(r"p\.([A-Za-z]{3}|\?)(\d+)([A-Za-z]{3}|Ter|\?|fs)?", label)
        if m:
            ref3 = m.group(1)
            alt3 = m.group(3) or "[UNK]"
            return ref3 if ref3 != "?" else "[UNK]", alt3 if alt3 != "?" else "[UNK]"
    return "[NONCODING]", "[NONCODING]"


def event_type_id_map(feature_vocabs: Dict[str, Dict[str, int]], event_type: str) -> int:
    return int(feature_vocabs.get("event_type_vocab", {}).get(event_type, 0))


def token_id(feature_vocabs: Dict[str, Dict[str, int]], vocab_name: str, token: str) -> int:
    vocab = feature_vocabs.get(vocab_name, {})
    if token in vocab:
        return int(vocab.get(token, 0))
    if token == "UNK" and "[UNK]" in vocab:
        return int(vocab.get("[UNK]", 0))
    if token == "[UNK]" and "UNK" in vocab:
        return int(vocab.get("UNK", 0))
    return int(vocab.get("[UNK]", vocab.get("UNK", 0)))


def variant_af_fields(variant: Dict[str, object]) -> Dict[str, object]:
    af_raw = variant.get("af", None)
    missing_raw = variant.get("af_missing", None)
    try:
        af_value = float(af_raw)
        if not math.isfinite(af_value):
            af_value = 0.0
            inferred_missing = True
        else:
            af_value = max(0.0, min(1.0, af_value))
            inferred_missing = False
    except Exception:
        af_value = 0.0
        inferred_missing = True
    af_missing = bool(missing_raw) if missing_raw is not None else inferred_missing
    af_source = str(variant.get("af_source") or ("UNKNOWN" if af_missing else "UNSPECIFIED"))
    return {"af": af_value, "af_missing": af_missing, "af_source": af_source}


def build_event_for_region(
    *,
    region: GeneRegion,
    variant: Dict[str, object],
    tx_index: TranscriptIndex,
    genome_seq: str,
    feature_vocabs: Dict[str, Dict[str, int]],
) -> Dict[str, object]:
    pos = int(variant["pos"])
    af_payload = variant_af_fields(variant)
    ref = str(variant["ref"]).upper()
    alt = str(variant["alt"]).upper()
    kind = "snv" if len(ref) == 1 and len(alt) == 1 else ("ins" if len(ref) < len(alt) else "del")
    nt_sig = nt_signature(ref, alt)

    if region.is_rna:
        tx = None
        label = format_rna_label(region.gene_name, pos, ref, alt, region)
        inside_body = region.gff_start <= pos <= region.gff_end
        event_type = "noncoding_snp" if kind == "snv" else "noncoding_indel"
        nt_rel = local_nt_position(pos, region.gff_start, region.gff_end, region.strand) if inside_body else abs(pos - (region.gff_start if pos < region.gff_start else region.gff_end))
        aa_ref_token = "[NONCODING]"
        aa_alt_token = "[NONCODING]"
        aa_pos = None
        site_index = nt_rel
        aa_anchor_source = "rna"
        in_coding = 0
        syn_flag_raw = 0
        lof_site_type = 0
        genome_position = pos
        event_anchor_kind = "nt"
        event_anchor_value = nt_rel
    else:
        tx, hgvs_c, hgvs_p = annotate_variant_cp(
            tx_index=tx_index,
            genome_seq=genome_seq,
            seqid=SEQID,
            genegrid=region.gene_name,
            pos_1based=pos,
            ref=ref,
            alt=alt,
        )
        if tx is None:
            label = hgvs_c or f"{region.gene_name}:c.{pos}{ref}>{alt}"
            event_type = "noncoding_snp" if kind == "snv" else "noncoding_indel"
            genome_position = pos
            aa_pos = None
            site_index = pos
            aa_anchor_source = "none"
            in_coding = 0
            syn_flag_raw = 0
            lof_site_type = 0
            event_anchor_kind = "genome"
            event_anchor_value = pos
            aa_ref_token, aa_alt_token = "[NONCODING]", "[NONCODING]"
            mutation_type_label = nt_sig if kind != "wt" else "REF"
            mutation_type = {
                "snv": {
                    "A2G": 3,
                    "G2A": 4,
                    "T2C": 5,
                    "C2T": 6,
                    "A2C": 7,
                    "C2A": 8,
                    "A2T": 9,
                    "T2A": 10,
                    "G2C": 11,
                    "C2G": 12,
                    "G2T": 13,
                    "T2G": 14,
                }.get(nt_sig, 0),
                "ins": 1,
                "del": 2,
            }.get(kind, 0)
            return {
                "site_index_1based": int(site_index if site_index is not None else 0),
                "genome_position": genome_position,
                "aa_position_1based": aa_pos,
                "event_anchor_kind": event_anchor_kind,
                "event_anchor_value": event_anchor_value,
                "aa_anchor_source": aa_anchor_source,
                "mutation_type": mutation_type,
                "mutation_type_label": mutation_type_label,
                "in_coding_region": in_coding,
                "syn_flag_raw": syn_flag_raw,
                "is_synonymous": False,
                "lof_site_type": lof_site_type,
                "aa_site_label": label,
                "event_type": event_type,
                "aa_ref_token": aa_ref_token,
                "aa_alt_token": aa_alt_token,
                "nt_signature_token": nt_sig,
                "aa_ref_id": token_id(feature_vocabs, "aa_ref_vocab", aa_ref_token),
                "aa_alt_id": token_id(feature_vocabs, "aa_alt_vocab", aa_alt_token),
                "event_type_id": event_type_id_map(feature_vocabs, event_type),
                "nt_signature_id": token_id(feature_vocabs, "nt_signature_vocab", nt_sig if nt_sig in feature_vocabs.get("nt_signature_vocab", {}) else "[UNK]"),
                **af_payload,
            }
        tx_gene_name = ""
        if tx is not None:
            tx_gene_name = str(tx.locus_tag or tx.gene or "").strip()
        display_gene_name = tx_gene_name or region.gene_name

        inside_cds = tx is not None and tx.start_1based <= pos <= tx.end_1based
        # Enhanced detection for start_lost / stop_lost
        # For SNVs we can precisely assess start/stop codon effect; for indels use a heuristics when they overlap terminal codons.
        direct_snv_effect: Optional[str] = None
        if kind == "snv":
            if inside_cds and hgvs_p and hgvs_p != "p.?":
                if hgvs_p == "p.=":
                    # Keep synonymous coding SNVs at nucleotide resolution so downstream
                    # analysis tables retain an exact position instead of a generic p.= label.
                    label = hgvs_c or f"{display_gene_name}:c.{gpos_to_cpos(tx, pos) if tx else pos}{ref}>{alt}"
                else:
                    label = f"{display_gene_name}:{hgvs_p}" if not hgvs_p.startswith(f"{display_gene_name}:") else hgvs_p
            else:
                label = hgvs_c or f"{display_gene_name}:c.{gpos_to_cpos(tx, pos) if tx else pos}{ref}>{alt}"
        else:
            label = hgvs_c or f"{display_gene_name}:c.{pos}{ref}>{alt}"
        # Detect start_lost / stop_lost for SNV more explicitly
        start_lost_flag = False
        stop_lost_flag = False
        try:
            if tx is not None:
                # cds sequence (sense strand)
                cds = get_cds_seq(genome_seq=genome_seq, tx=tx)
                cpos = gpos_to_cpos(tx, pos) if tx else None
                if cpos is not None and kind == "snv":
                    idx0 = cpos - 1
                    codon_start = (idx0 // 3) * 3
                    if codon_start + 3 <= len(cds):
                        codon_ref = cds[codon_start:codon_start + 3]
                        # apply strand-aware base
                        ref_base = ref if tx.strand == "+" else revcomp(ref)
                        alt_base = alt if tx.strand == "+" else revcomp(alt)
                        offset = idx0 % 3
                        codon_alt_list = list(codon_ref)
                        codon_alt_list[offset] = alt_base
                        codon_alt = "".join(codon_alt_list)
                        stop_codons = {"TAA", "TAG", "TGA"}
                        # start_lost: affected codon is the first codon and original was ATG (start) but alt is not ATG
                        if codon_start == 0 and codon_ref.upper() == "ATG" and codon_alt.upper() != "ATG":
                            start_lost_flag = True
                        # stop_lost: affected codon is the terminal codon and original is stop but alt is not
                        aa_pos = (idx0 // 3) + 1
                        last_aa_pos = (len(cds) // 3)
                        if aa_pos == last_aa_pos and codon_ref.upper() in stop_codons and codon_alt.upper() not in stop_codons:
                            stop_lost_flag = True
                        direct_ref_aa = translate_codon(codon_ref.upper())
                        direct_alt_aa = translate_codon(codon_alt.upper())
                        if direct_ref_aa is not None and direct_alt_aa is not None:
                            if direct_ref_aa == direct_alt_aa:
                                direct_snv_effect = "synonymous"
                            elif direct_alt_aa == "*":
                                direct_snv_effect = "nonsense"
                            else:
                                direct_snv_effect = "missense"
                else:
                    # heuristics for indels overlapping first/last codons
                    if tx is not None and (kind in {"del", "ins"}):
                        # compute genomic coords of first and last codons
                        if tx.strand == "+":
                            first_g_coords = (tx.start_1based, tx.start_1based + 2)
                            last_g_coords = (tx.end_1based - 2, tx.end_1based)
                        else:
                            first_g_coords = (tx.end_1based - 2, tx.end_1based)
                            last_g_coords = (tx.start_1based, tx.start_1based + 2)
                        var_start = pos
                        var_end = pos + len(ref) - 1
                        # overlap checks
                        def overlaps(a0, a1, b0, b1):
                            return not (a1 < b0 or b1 < a0)
                        if overlaps(var_start, var_end, first_g_coords[0], first_g_coords[1]):
                            start_lost_flag = True
                        if overlaps(var_start, var_end, last_g_coords[0], last_g_coords[1]):
                            stop_lost_flag = True
        except Exception:
            pass
        # Detect stop_gained by simulating variant on CDS (restricted to SNV or in-frame indels)
        stop_gained_flag = False
        try:
            if tx is not None and (kind == "snv" or (kind in {"ins", "del"} and (abs(len(alt) - len(ref)) % 3 == 0))):
                varnorm = normalize_vcf_like(pos, ref, alt)
                cds_ref = get_cds_seq(genome_seq=genome_seq, tx=tx)
                def apply_variant_to_cds(var: 'VariantNorm', tx: 'Transcript', cds: str) -> Optional[str]:
                    if var.kind == 'snv':
                        cpos = gpos_to_cpos(tx, var.g_start_1based)
                        if cpos is None:
                            return None
                        idx0 = int(cpos) - 1
                        cds_list = list(cds)
                        ref_b = var.ref if tx.strand == '+' else revcomp(var.ref)
                        alt_b = var.alt if tx.strand == '+' else revcomp(var.alt)
                        if idx0 < 0 or idx0 >= len(cds_list):
                            return None
                        cds_list[idx0] = alt_b
                        return ''.join(cds_list)
                    if var.kind == 'del':
                        c1 = gpos_to_cpos(tx, var.g_start_1based)
                        c2 = gpos_to_cpos(tx, var.g_end_1based)
                        if c1 is None or c2 is None:
                            return None
                        i0 = int(c1) - 1
                        i1 = int(c2) - 1
                        i_start, i_end = sorted((i0, i1))
                        if i_start < 0 or i_end >= len(cds):
                            return None
                        return cds[:i_start] + cds[i_end+1:]
                    if var.kind == 'ins':
                        left_cpos = gpos_to_cpos(tx, var.ins_left_1based)
                        right_cpos = gpos_to_cpos(tx, var.ins_right_1based)
                        if left_cpos is None or right_cpos is None:
                            return None
                        insert_after_cpos = min(int(left_cpos), int(right_cpos))
                        idx0 = insert_after_cpos
                        ins_seq = var.ins_seq if tx.strand == '+' else revcomp(var.ins_seq)
                        return cds[:idx0] + ins_seq + cds[idx0:]
                    return None
                new_cds = apply_variant_to_cds(varnorm, tx, cds_ref)
                if new_cds is not None:
                    def translate_seq(dna: str) -> str:
                        out = []
                        for i in range(0, len(dna) - 2, 3):
                            cod = dna[i:i+3].upper()
                            aa = translate_codon(cod)
                            out.append(aa if aa is not None else '?')
                        return ''.join(out)
                    aa_ref = translate_seq(cds_ref)
                    aa_new = translate_seq(new_cds)
                    def first_stop_idx(aa: str) -> Optional[int]:
                        try:
                            return aa.index('*')
                        except ValueError:
                            return None
                    s_ref = first_stop_idx(aa_ref)
                    s_new = first_stop_idx(aa_new)
                    if s_new is not None and (s_ref is None or s_new < s_ref):
                        stop_gained_flag = True
        except Exception:
            pass
        if not inside_cds:
            event_type = "noncoding_snp" if kind == "snv" else "noncoding_indel"
        else:
            if stop_gained_flag:
                event_type = "nonsense"
            elif start_lost_flag:
                event_type = "start_lost"
            elif stop_lost_flag:
                event_type = "stop_lost"
            elif direct_snv_effect is not None:
                event_type = direct_snv_effect
            else:
                event_type = classify_coding_event(kind, label, True, ref, alt)
        cpos = gpos_to_cpos(tx, pos) if tx else None
        aa_pos = ((cpos - 1) // 3 + 1) if cpos else None
        site_index = aa_pos or cpos or pos
        aa_anchor_source = "aa_site" if aa_pos else ("c_site" if cpos else "genome")
        genome_position = pos
        event_anchor_kind = "aa" if aa_pos else ("nt" if cpos else "genome")
        event_anchor_value = aa_pos or cpos or pos
        syn_flag_raw = 1 if event_type == "synonymous" else 0
        lof_site_type = 1 if event_type in {"nonsense", "stop_gained"} else 2 if event_type == "frameshift" else 3 if event_type == "start_lost" else 4 if event_type == "stop_lost" else 0
        if event_type == "synonymous":
            aa_ref_token, aa_alt_token = "[SYN]", "[SYN]"
        elif event_type == "noncoding_snp" or event_type == "noncoding_indel":
            aa_ref_token, aa_alt_token = "[NONCODING]", "[NONCODING]"
        elif event_type == "frameshift":
            aa_ref_token, aa_alt_token = "[FS]", "[FS]"
        elif event_type == "inframe_indel":
            aa_ref_token, aa_alt_token = "[INDEL]", "[INDEL]"
        elif event_type == "start_lost":
            aa_ref_token, aa_alt_token = "[START_LOST]", "[START_LOST]"
        elif event_type == "stop_lost":
            aa_ref_token, aa_alt_token = "[STOP_LOST]", "[STOP_LOST]"
        elif hgvs_p and hgvs_p.startswith("p.") and hgvs_p not in {"p.?", "p.="}:
            m = re.fullmatch(r"p\.([A-Za-z]{3}|\?)(\d+)([A-Za-z]{3}|Ter|\?|fs)?", hgvs_p)
            if m:
                aa_ref_token = m.group(1) if m.group(1) != "?" else "[UNK]"
                aa_alt_token = m.group(3) if m.group(3) not in {None, "?"} else "[UNK]"
            else:
                aa_ref_token, aa_alt_token = "[UNK]", "[UNK]"
        else:
            aa_ref_token, aa_alt_token = "[NONCODING]", "[NONCODING]"
        mutation_type_label = nt_sig if kind != "wt" else "REF"
        mutation_type = {
            "snv": {
                "A2G": 3,
                "G2A": 4,
                "T2C": 5,
                "C2T": 6,
                "A2C": 7,
                "C2A": 8,
                "A2T": 9,
                "T2A": 10,
                "G2C": 11,
                "C2G": 12,
                "G2T": 13,
                "T2G": 14,
            }.get(nt_sig, 0),
            "ins": 1,
            "del": 2,
        }.get(kind, 0)
        event_payload = {
            "site_index_1based": int(site_index if site_index is not None else 0),
            "genome_position": genome_position,
            "aa_position_1based": aa_pos,
            "event_anchor_kind": event_anchor_kind,
            "event_anchor_value": event_anchor_value,
            "aa_anchor_source": aa_anchor_source,
            "mutation_type": mutation_type,
            "mutation_type_label": mutation_type_label,
            "in_coding_region": 1 if not region.is_rna and label.startswith(f"{display_gene_name}:p.") else 0 if region.is_rna else int((tx is not None and tx.start_1based <= pos <= tx.end_1based)),
            "syn_flag_raw": syn_flag_raw if not region.is_rna else 0,
            "is_synonymous": event_type == "synonymous",
            "lof_site_type": lof_site_type,
            "aa_site_label": label,
            "event_type": event_type,
            "aa_ref_token": aa_ref_token,
            "aa_alt_token": aa_alt_token,
            "nt_signature_token": nt_sig,
            "aa_ref_id": token_id(feature_vocabs, "aa_ref_vocab", aa_ref_token),
            "aa_alt_id": token_id(feature_vocabs, "aa_alt_vocab", aa_alt_token),
            "event_type_id": event_type_id_map(feature_vocabs, event_type),
            "nt_signature_id": token_id(feature_vocabs, "nt_signature_vocab", nt_sig if nt_sig in feature_vocabs.get("nt_signature_vocab", {}) else "UNK"),
            **af_payload,
        }
        nt_slot_ids = compute_nt_signature_slots(
            tx=tx, pos=pos, ref=ref, alt=alt, feature_vocabs=feature_vocabs
        )
        if nt_slot_ids is not None:
            event_payload["nt_signature_slot_ids"] = nt_slot_ids
        return _event_with_resolved_gene_fields(event_payload, region=region, tx=tx, label=label)



def _event_with_resolved_gene_fields(event: Dict[str, object], *, region: GeneRegion, tx: Optional[Transcript], label: str) -> Dict[str, object]:
    if tx is None:
        return event
    resolved_gene = str(tx.locus_tag or tx.gene or "").strip()
    if not resolved_gene:
        return event
    event["genegrid_name"] = region.gene_name
    event["resolved_gene_name"] = resolved_gene
    event["resolved_site_label"] = label
    return event

def make_conservative_fallback_event(
    *,
    region: GeneRegion,
    variant: Dict[str, object],
    feature_vocabs: Dict[str, Dict[str, int]],
) -> Dict[str, object]:
    pos = int(variant["pos"])
    af_payload = variant_af_fields(variant)
    ref = str(variant["ref"]).upper()
    alt = str(variant["alt"]).upper()
    kind = "snv" if len(ref) == 1 and len(alt) == 1 else ("ins" if len(ref) < len(alt) else "del")
    nt_sig = nt_signature(ref, alt)

    if region.is_rna:
        label = format_rna_label(region.gene_name, pos, ref, alt, region)
        event_type = "noncoding_snp" if kind == "snv" else "noncoding_indel"
        event_anchor_kind = "nt"
        event_anchor_value = pos
        aa_anchor_source = "rna"
    else:
        label = f"{region.gene_name}:c.{pos}{ref}>{alt}"
        event_type = "noncoding_snp" if kind == "snv" else "noncoding_indel"
        event_anchor_kind = "genome"
        event_anchor_value = pos
        aa_anchor_source = "none"

    mutation_type = {
        "snv": {
            "A2G": 3,
            "G2A": 4,
            "T2C": 5,
            "C2T": 6,
            "A2C": 7,
            "C2A": 8,
            "A2T": 9,
            "T2A": 10,
            "G2C": 11,
            "C2G": 12,
            "G2T": 13,
            "T2G": 14,
        }.get(nt_sig, 0),
        "ins": 1,
        "del": 2,
    }.get(kind, 0)

    return {
        "site_index_1based": pos,
        "genome_position": pos,
        "aa_position_1based": None,
        "event_anchor_kind": event_anchor_kind,
        "event_anchor_value": event_anchor_value,
        "aa_anchor_source": aa_anchor_source,
        "mutation_type": mutation_type,
        "mutation_type_label": nt_sig if kind != "wt" else "REF",
        "in_coding_region": 0,
        "syn_flag_raw": 0,
        "is_synonymous": False,
        "lof_site_type": 0,
        "aa_site_label": label,
        "event_type": event_type,
        "aa_ref_token": "[NONCODING]",
        "aa_alt_token": "[NONCODING]",
        "nt_signature_token": nt_sig,
        "aa_ref_id": token_id(feature_vocabs, "aa_ref_vocab", "[NONCODING]"),
        "aa_alt_id": token_id(feature_vocabs, "aa_alt_vocab", "[NONCODING]"),
        "event_type_id": event_type_id_map(feature_vocabs, event_type),
        "nt_signature_id": token_id(feature_vocabs, "nt_signature_vocab", nt_sig if nt_sig in feature_vocabs.get("nt_signature_vocab", {}) else "UNK"),
        **af_payload,
    }


def make_wt_event(feature_vocabs: Dict[str, Dict[str, int]]) -> Dict[str, object]:
    return {
        "site_index_1based": 0,
        "genome_position": None,
        "aa_position_1based": None,
        "event_anchor_kind": "none",
        "event_anchor_value": None,
        "aa_anchor_source": "none",
        "mutation_type": 0,
        "mutation_type_label": "REF",
        "in_coding_region": 0,
        "syn_flag_raw": 0,
        "is_synonymous": False,
        "lof_site_type": 0,
        "aa_site_label": ".",
        "event_type": "wt",
        "aa_ref_token": "[WT]",
        "aa_alt_token": "[WT]",
        "nt_signature_token": "REF",
        "aa_ref_id": token_id(feature_vocabs, "aa_ref_vocab", "[WT]"),
        "aa_alt_id": token_id(feature_vocabs, "aa_alt_vocab", "[WT]"),
        "event_type_id": event_type_id_map(feature_vocabs, "wt"),
        "nt_signature_id": token_id(feature_vocabs, "nt_signature_vocab", "REF"),
        "af": 0.0,
        "af_missing": True,
        "af_source": "WT",
    }


def build_sample_json(
    *,
    sample_id: str,
    source_file: str,
    variants: Sequence[Dict[str, object]],
    regions_df: pd.DataFrame,
    tx_index: TranscriptIndex,
    genome_seq: str,
    feature_vocabs: Dict[str, Dict[str, int]],
) -> Dict[str, object]:
    gene_events: Dict[str, List[Dict[str, object]]] = {}
    region_rows = regions_df.to_dict("records")
    filtered_variants: List[Dict[str, object]] = []
    ref_mismatch_count = 0
    for variant in variants:
        try:
            pos = int(variant["pos"])
            ref = str(variant["ref"]).upper()
        except Exception:
            continue
        ref_from_fasta = genome_seq[pos - 1: pos - 1 + len(ref)].upper() if pos > 0 else ""
        if ref_from_fasta != ref:
            ref_mismatch_count += 1
            continue
        filtered_variants.append(variant)

    for row in region_rows:
        gene_name = str(row.get("GenGrid") or "").strip()
        if not gene_name:
            continue
        region = GeneRegion(
            gene_name=gene_name,
            gene_candidates=tuple(row.get("gene_candidates") or []),
            gff_name=str(row.get("resolved_gff_gene") or gene_name),
            strand=str(row.get("gff_strand") or "+"),
            gff_start=int(row.get("gff_start") or 0),
            gff_end=int(row.get("gff_end") or 0),
            expanded_start=int(row.get("start") or 0),
            expanded_end=int(row.get("end") or 0),
            is_rna=bool(row.get("is_rna")),
            upstream_bp=int(row.get("upstream_bp") or 0),
            downstream_bp=int(row.get("downstream_bp") or 0),
        )
        events: List[Dict[str, object]] = []
        for variant in filtered_variants:
            pos = int(variant["pos"])
            if not region.contains(pos):
                continue
            event = build_event_for_region(
                    region=region,
                    variant=variant,
                    tx_index=tx_index,
                    genome_seq=genome_seq,
                    feature_vocabs=feature_vocabs,
                )
            if event is None:
                event = make_conservative_fallback_event(
                    region=region,
                    variant=variant,
                    feature_vocabs=feature_vocabs,
                )
            events.append(event)

        if not events:
            events = [make_wt_event(feature_vocabs)]
        gene_events[gene_name] = events

    genes_payload = []
    for row in region_rows:
        gene_name = str(row.get("GenGrid") or "").strip()
        if not gene_name:
            continue
        events = gene_events.get(gene_name, [make_wt_event(feature_vocabs)])
        genes_payload.append({
            "gene_name": gene_name,
            "gene_name_raw": gene_name,
            "num_events": len(events),
            "events": events,
        })

    return {
        "dataset": "final",
        "strain_id": sample_id,
        "source_file": source_file,
        "num_genes": len(genes_payload),
        "num_ref_mismatch_skipped": int(ref_mismatch_count),
        "generated_at": datetime.now().isoformat(timespec="seconds"),
        "genes": genes_payload,
    }


def write_genegrid_ext(regions_df: pd.DataFrame, out_path: Path) -> None:
    cols = [
        c
        for c in [
            "GenGrid",
            "Gene(s)",
            "drug_WHO",
            "drug_match",
            "type",
            "start",
            "end",
            "direction",
            "new_flag",
            "new_drug",
            "reference",
            "resolved_gff_gene",
            "gff_start",
            "gff_end",
            "gff_strand",
            "gene_biotype",
            "upstream_bp",
            "downstream_bp",
            "upstream_extend_label",
            "downstream_extend_label",
        ]
        if c in regions_df.columns
    ]
    regions_df[cols].to_csv(out_path, index=False)


def collect_vcf_files(vcf_dir: Path, vcf_file: Optional[Path]) -> List[Path]:
    if vcf_file is not None:
        return [vcf_file]
    files = sorted(vcf_dir.glob("*.vcf")) + sorted(vcf_dir.glob("*.all.vcf"))
    uniq: List[Path] = []
    seen = set()
    for p in files:
        if p.name not in seen:
            uniq.append(p)
            seen.add(p.name)
    return uniq


def main() -> None:
    global SEQID
    parser = argparse.ArgumentParser(description="Direct VCF -> final_processed_input JSON generator")
    parser.add_argument("--vcf_dir", default=str(PACKAGE_ROOT / "data" / "final_vcf"))
    parser.add_argument("--vcf_file", default="", help="Process a single VCF file")
    parser.add_argument("--output_dir", default=str(PACKAGE_ROOT / "data" / "final_processed_input_direct"))
    parser.add_argument("--genegrid_file", default=str(PACKAGE_ROOT / "data" / "drug_genegrid_ext_completed.csv"))
    parser.add_argument("--gff_file", default=str(PACKAGE_ROOT / "data" / "genomic.gff"))
    parser.add_argument("--fasta_file", default=str(PACKAGE_ROOT / "data" / "sequence.fasta"))
    parser.add_argument("--feature_vocabs", default="", help="Optional existing feature_vocabs.json to reuse/patch; omit to auto-generate a complete vocab from code-defined token space")
    parser.add_argument("--seqid", default=SEQID, help="Sequence ID to match CHROM in VCF (default from code)")
    parser.add_argument("--max_samples", type=int, default=0)
    parser.add_argument("--write_genegrid_ext", action="store_true")
    parser.add_argument(
        "--require_pass_filter",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Only keep VCF records with FILTER PASS or . (default: true)",
    )
    parser.add_argument(
        "--snv_af_threshold",
        type=float,
        default=0.0,
        help="Minimum SNV allele frequency when AF/FREQ/AD is available; set 0 to disable SNV AF filtering (default: 0.0)",
    )
    args = parser.parse_args()

    out_dir = Path(args.output_dir)
    sample_dir = out_dir / "samples"
    sample_dir.mkdir(parents=True, exist_ok=True)

    gff_path = Path(args.gff_file)
    fasta_path = Path(args.fasta_file)
    genegrid_path = Path(args.genegrid_file)
    fv_path = Path(args.feature_vocabs) if str(args.feature_vocabs).strip() else None
    if fv_path is not None and fv_path.exists():
        feature_vocabs = ensure_feature_vocabs(load_feature_vocabs(fv_path))
        print(f"[info] Reusing and correcting existing feature_vocabs: {fv_path}")
    else:
        feature_vocabs = ensure_feature_vocabs({})
        print("[info] No existing feature_vocabs provided; generated the full vocabulary from the definitions in code")
        try:
            write_feature_vocabs(out_dir, feature_vocabs)
        except Exception:
            pass

    # Warn if the vocabulary is missing key fields
    if len(feature_vocabs.get('aa_ref_vocab', {})) <= 2:
        print("[warn] aa_ref_vocab is too small; the reference amino-acid embedding will be ineffective")
    if len(feature_vocabs.get('nt_signature_vocab', {})) <= 2:
        print("[warn] nt_signature_vocab is too small; the nucleotide signature embedding will be ineffective")
    vcf_file = Path(args.vcf_file) if args.vcf_file else None
    vcf_files = collect_vcf_files(Path(args.vcf_dir), vcf_file)
    if args.max_samples > 0:
        vcf_files = vcf_files[: args.max_samples]

    gff_seqid, accepted_vcf_seqids, observed_vcf_seqids = resolve_reference_seqids(
        gff_path=gff_path,
        vcf_files=vcf_files,
        preferred_seqid=args.seqid,
    )
    SEQID = gff_seqid
    print(f"[info] GFF/CDS seqid: {gff_seqid}")
    print(f"[info] Accepted VCF seqids: {', '.join(accepted_vcf_seqids)}")
    if observed_vcf_seqids and sorted(set(observed_vcf_seqids)) != sorted(set(accepted_vcf_seqids)):
        print(f"[warn] Observed VCF seqid={observed_vcf_seqids} does not fully match the GFF seqid aliases; matched automatically where possible")

    genome_seq = load_reference_sequence(fasta_path)
    gff_meta = load_gff_gene_meta(gff_path)
    regions_df = load_genegrid_regions(genegrid_path, gff_meta)
    tx_index = build_tx_index(gff_path=gff_path, seqid=SEQID)
    if not tx_index.transcripts:
        raise ValueError(f"Transcript index is empty; check that the GFF seqid is correct: {SEQID}")

    write_feature_vocabs(out_dir, feature_vocabs)

    if args.write_genegrid_ext:
        write_genegrid_ext(regions_df, out_dir / "drug_genegrid_ext.csv")

    manifest_lines: List[Dict[str, object]] = []
    summary = {
        "dataset": "final",
        "root_dir": str(PACKAGE_ROOT / "data"),
        "input_dirs": [str(args.vcf_dir)] if vcf_file is None else [str(vcf_file.parent)],
        "gff_file": str(gff_path),
        "drug_genegrid_file": str(genegrid_path),
        "output_dir": str(out_dir),
        "gff_seqid": gff_seqid,
        "accepted_vcf_seqids": accepted_vcf_seqids,
        "observed_vcf_seqids": observed_vcf_seqids,
        "num_samples": 0,
        "num_genes": int(len(regions_df)),
        "num_events": 0,
        "generated_at": datetime.now().isoformat(timespec="seconds"),
    }

    for vf in vcf_files:
        sample_id = vf.stem.replace(".all", "")
        variants = read_vcf_records(
            vf,
            accepted_seqids=accepted_vcf_seqids,
            require_pass_filter=bool(args.require_pass_filter),
            snv_af_threshold=float(args.snv_af_threshold),
        )
        sample = build_sample_json(
            sample_id=sample_id,
            source_file=vf.name,
            variants=variants,
            regions_df=regions_df,
            tx_index=tx_index,
            genome_seq=genome_seq,
            feature_vocabs=feature_vocabs,
        )
        out_path = sample_dir / f"annotated_{sample_id}_var_filtered_reshaped.json"
        with out_path.open("w", encoding="utf-8") as f:
            json.dump(sample, f, ensure_ascii=True, indent=2)
        manifest_lines.append({
            "strain_id": sample_id,
            "source_file": vf.name,
            "processed_file": str(Path("samples") / out_path.name),
            "num_genes": sample["num_genes"],
            "num_ref_mismatch_skipped": int(sample.get("num_ref_mismatch_skipped", 0)),
        })
        summary["num_samples"] += 1
        summary["num_events"] += sum(len(g["events"]) for g in sample["genes"])
        summary["num_ref_mismatch_skipped"] = int(summary.get("num_ref_mismatch_skipped", 0)) + int(sample.get("num_ref_mismatch_skipped", 0))

    with (out_dir / "manifest.jsonl").open("w", encoding="utf-8") as f:
        for item in manifest_lines:
            f.write(json.dumps(item, ensure_ascii=True) + "\n")

    with (out_dir / "summary.json").open("w", encoding="utf-8") as f:
        json.dump(summary, f, ensure_ascii=True, indent=2)

    print(f"Done: {summary['num_samples']} samples -> {out_dir}")


if __name__ == "__main__":
    main()
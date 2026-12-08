#!/usr/bin/env python3
"""Utilities for resolving GeneGrid-level mutation labels to concrete genes."""

from __future__ import annotations

import ast
import re
from functools import lru_cache
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import pandas as pd

PACKAGE_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_DR_ROOT = PACKAGE_ROOT / "data"


def _norm(value: Any) -> str:
    text = str(value or "").strip()
    if text.lower() in {"", "nan", "none", "null"}:
        return ""
    return text


def _revcomp(seq: str) -> str:
    comp = str.maketrans("ACGTNacgtn", "TGCANtgcan")
    return str(seq or "").translate(comp)[::-1]


def _parse_gff_attributes(attr: str) -> Dict[str, str]:
    out: Dict[str, str] = {}
    for part in str(attr or "").split(";"):
        if "=" not in part:
            continue
        key, value = part.split("=", 1)
        out[key.strip()] = value.strip()
    return out


def _parse_gene_list(value: Any) -> List[str]:
    if isinstance(value, (list, tuple, set)):
        return [_norm(x) for x in value if _norm(x)]
    text = _norm(value)
    if not text:
        return []
    try:
        parsed = ast.literal_eval(text)
        if isinstance(parsed, (list, tuple, set)):
            return [_norm(x) for x in parsed if _norm(x)]
        if isinstance(parsed, str):
            return [_norm(parsed)] if _norm(parsed) else []
    except Exception:
        pass
    return [x.strip().strip("'\"") for x in text.split(",") if x.strip().strip("'\"")]


@lru_cache(maxsize=8)
def load_gff_locus_to_gene_map(gff_path: str = str(DEFAULT_DR_ROOT / "genomic.gff")) -> Dict[str, str]:
    path = Path(gff_path)
    locus_to_gene: Dict[str, str] = {}
    if not path.is_file():
        return locus_to_gene
    with path.open("r", encoding="utf-8", errors="ignore") as handle:
        for raw in handle:
            line = raw.strip()
            if not line or line.startswith("#"):
                continue
            parts = line.split("\t")
            if len(parts) < 9 or parts[2] not in {"gene", "CDS"}:
                continue
            attrs = _parse_gff_attributes(parts[8])
            locus = attrs.get("locus_tag")
            gene = attrs.get("gene") or attrs.get("Name")
            if locus and gene:
                locus_clean = str(locus).strip().lower()
                gene_clean = str(gene).strip()
                if gene_clean and not gene_clean.startswith("NP_") and not gene_clean.startswith("YP_"):
                    locus_to_gene[locus_clean] = gene_clean
    return locus_to_gene


def resolve_canonical_gene_name(name: str, gff_path: str = str(DEFAULT_DR_ROOT / "genomic.gff")) -> str:
    cleaned = _norm(name)
    if not cleaned:
        return cleaned
    if "-" in cleaned:
        # Resolve composite parts (e.g. Rv0528-ccsA -> Rv0528-ccsA, Rv0667-rpoC -> rpoB-rpoC)
        parts = [resolve_canonical_gene_name(p, gff_path=gff_path) for p in cleaned.split("-")]
        return "-".join(parts)
    locus_map = load_gff_locus_to_gene_map(gff_path)
    return locus_map.get(cleaned.lower(), cleaned)


@lru_cache(maxsize=8)
def load_gff_gene_meta(gff_path: str = str(DEFAULT_DR_ROOT / "genomic.gff")) -> Dict[str, Dict[str, Any]]:
    path = Path(gff_path)
    meta: Dict[str, Dict[str, Any]] = {}
    if not path.is_file():
        return meta
    with path.open("r", encoding="utf-8", errors="ignore") as handle:
        for raw in handle:
            line = raw.strip()
            if not line or line.startswith("#"):
                continue
            parts = line.split("\t")
            if len(parts) < 9 or parts[2] not in {"gene", "rRNA", "tRNA", "ncRNA", "tmRNA", "sRNA", "misc_RNA", "CDS"}:
                continue
            try:
                start = int(parts[3])
                end = int(parts[4])
            except Exception:
                continue
            attrs = _parse_gff_attributes(parts[8])
            gene_biotype = str(attrs.get("gene_biotype", "")).lower()
            gbkey = str(attrs.get("gbkey", "")).lower()
            feature = parts[2]
            is_rna = feature.lower() in {"rrna", "trna", "ncrna", "tmrna", "srna", "misc_rna"} or "rna" in gene_biotype or gbkey in {"rrna", "trna", "ncrna", "tmrna", "srna"}
            rec = {
                "start": min(start, end),
                "end": max(start, end),
                "strand": parts[6].strip() if parts[6].strip() in {"+", "-"} else "+",
                "is_rna": bool(is_rna),
                "feature": feature,
            }
            names = [attrs.get("gene"), attrs.get("Name"), attrs.get("locus_tag")]
            for name in names:
                cleaned = _norm(name)
                if not cleaned:
                    continue
                meta.setdefault(cleaned, rec)
                meta.setdefault(cleaned.lower(), rec)
    return meta


@lru_cache(maxsize=8)
def load_genegrid_members(genegrid_path: str = str(DEFAULT_DR_ROOT / "drug_genegrid.csv")) -> Dict[str, List[str]]:
    path = Path(genegrid_path)
    out: Dict[str, List[str]] = {}
    if not path.is_file():
        return out
    try:
        df = pd.read_csv(path, encoding="gb18030")
    except Exception:
        try:
            df = pd.read_csv(path)
        except Exception:
            return out
    for _, row in df.iterrows():
        genegrid = _norm(row.get("GenGrid"))
        if not genegrid:
            continue
        members = _parse_gene_list(row.get("Gene(s)"))
        if not members and "-" in genegrid:
            members = [x.strip() for x in genegrid.split("-") if x.strip()]
        out[genegrid] = members
        out[genegrid.lower()] = members
    return out


def genegrid_members(genegrid: str, *, genegrid_path: str = str(DEFAULT_DR_ROOT / "drug_genegrid.csv")) -> List[str]:
    text = _norm(genegrid)
    if not text:
        return []
    mapping = load_genegrid_members(genegrid_path)
    members = mapping.get(text) or mapping.get(text.lower()) or []
    if not members and "-" in text:
        members = [x.strip() for x in text.split("-") if x.strip()]
    return members


def _meta_for_gene(gene: str, *, gff_path: str) -> Optional[Dict[str, Any]]:
    meta = load_gff_gene_meta(gff_path)
    text = _norm(gene)
    if not text:
        return None
    return meta.get(text) or meta.get(text.lower())


def resolve_display_gene_for_event(
    *,
    genegrid_name: str,
    event: Dict[str, Any],
    fallback_gene: str,
    gff_path: str = str(DEFAULT_DR_ROOT / "genomic.gff"),
    genegrid_path: str = str(DEFAULT_DR_ROOT / "drug_genegrid.csv"),
) -> str:
    explicit = _norm(event.get("resolved_gene_name") or event.get("display_gene_name"))
    if explicit and "-" not in explicit:
        return resolve_canonical_gene_name(explicit, gff_path=gff_path)

    fallback = _norm(fallback_gene)
    if fallback and "-" not in fallback:
        return resolve_canonical_gene_name(fallback, gff_path=gff_path)

    pos_raw = event.get("genome_position")
    try:
        pos = int(pos_raw)
    except Exception:
        return resolve_canonical_gene_name(fallback, gff_path=gff_path)

    members = genegrid_members(genegrid_name or fallback, genegrid_path=genegrid_path)
    if not members:
        return resolve_canonical_gene_name(fallback, gff_path=gff_path)

    best_gene = ""
    best_dist: Optional[int] = None
    for member in members:
        rec = _meta_for_gene(member, gff_path=gff_path)
        if not rec:
            continue
        start = int(rec["start"])
        end = int(rec["end"])
        if start <= pos <= end:
            return resolve_canonical_gene_name(member, gff_path=gff_path)
        dist = start - pos if pos < start else pos - end
        if best_dist is None or dist < best_dist:
            best_dist = dist
            best_gene = member
    return resolve_canonical_gene_name(best_gene or fallback, gff_path=gff_path)


def _parse_ref_alt(mutation_label: Any, event: Optional[Dict[str, Any]] = None) -> Optional[Tuple[str, str]]:
    labels = [_norm(mutation_label)]
    if event is not None:
        labels.extend([_norm(event.get("nt_signature_token")), _norm(event.get("nt_signature"))])
    for label in labels:
        m = re.fullmatch(r"([ACGT])2([ACGT])", label.upper())
        if m:
            return m.group(1), m.group(2)
        m = re.fullmatch(r"([ACGT])>([ACGT])", label.upper())
        if m:
            return m.group(1), m.group(2)
    return None


def local_hgvs_label_for_event(
    *,
    gene_name: str,
    event: Dict[str, Any],
    mutation_label: Any,
    fallback_site_label: Any = "",
    gff_path: str = str(DEFAULT_DR_ROOT / "genomic.gff"),
) -> str:
    gene = resolve_canonical_gene_name(_norm(gene_name), gff_path=gff_path)
    current = _norm(event.get("resolved_site_label") or fallback_site_label)
    if not gene or "-" in gene:
        return current

    # Translate prefix in current label if it contains old Rv locus tag (e.g. Rv0667:p.Ser450Leu -> rpoB:p.Ser450Leu)
    if ":" in current:
        old_prefix, rest = current.split(":", 1)
        old_prefix_norm = _norm(old_prefix)
        # Check if old prefix matches an Rv tag
        if old_prefix_norm.lower().startswith("rv"):
            current = f"{resolve_canonical_gene_name(old_prefix_norm, gff_path=gff_path)}:{rest}"

    if re.search(r"(^|:)p\.", current) and not re.search(r"p\.(=|Syn|\?)", current):
        if ":" in current:
            _old_gene, rest = current.split(":", 1)
            return f"{gene}:{rest}"
        return f"{gene}:{current}"

    pos_raw = event.get("genome_position")
    ref_alt = _parse_ref_alt(mutation_label, event)
    try:
        pos = int(pos_raw)
    except Exception:
        return current
    rec = _meta_for_gene(gene, gff_path=gff_path)
    if not rec:
        return current

    kind = "n" if bool(rec.get("is_rna")) else "c"
    start = int(rec["start"])
    end = int(rec["end"])
    strand = str(rec.get("strand") or "+")
    if strand == "-":
        if start <= pos <= end:
            coord = str(end - pos + 1)
        elif pos > end:
            coord = f"-{pos - end}"
        else:
            coord = f"*{start - pos}"
    else:
        if start <= pos <= end:
            coord = str(pos - start + 1)
        elif pos < start:
            coord = f"-{start - pos}"
        else:
            coord = f"*{pos - end}"

    if ref_alt is not None:
        ref, alt = ref_alt
        if strand == "-":
            ref = _revcomp(ref)
            alt = _revcomp(alt)
        return f"{gene}:{kind}.{coord}{ref}>{alt}"

    mut_txt = _norm(mutation_label).upper()
    if mut_txt == "DEL":
        return f"{gene}:{kind}.{coord}del"
    if mut_txt == "INS":
        return f"{gene}:{kind}.{coord}ins"
    return f"{gene}:{kind}.{coord}"

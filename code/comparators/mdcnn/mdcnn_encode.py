#!/usr/bin/env python3
"""Encode VCF calls onto the MD-CNN 18-locus alignment template (Green et al. 2022).
"""
from __future__ import annotations

import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Sequence, Tuple

import numpy as np

ACGT = "ACGT"
BASE_TO_COLUMN = {"A": 0, "C": 1, "T": 2, "G": 3, "-": 4}
GAP_CHAR = "-"
#   alphabet = ["A", "T", "G", "C", "-"]
SEQID_ALIASES = ({"NC_000962.3", "chr1", "1", "NC_000962"},)


# --------------------------------------------------------------------------- #
# --------------------------------------------------------------------------- #
@dataclass
class LocusSpec:
    locus: List[str]
    coords: np.ndarray
    width: np.ndarray

    @property
    def n_cols(self) -> int:
        return int(self.coords.shape[0])

    @property
    def n_loci(self) -> int:
        return len(self.locus)

    def valid_mask(self, l: int) -> np.ndarray:
        w = int(self.width[l])
        col = self.coords[:w, l]
        return col > 0


def load_locus_spec(path: str | Path) -> LocusSpec:
    z = np.load(path, allow_pickle=False)
    return LocusSpec(locus=[str(x) for x in z["locus"]],
                     coords=z["coords"].astype(np.int32),
                     width=z["width"].astype(np.int32))


# --------------------------------------------------------------------------- #
# --------------------------------------------------------------------------- #
def read_fasta(path: str | Path) -> Dict[str, str]:
    recs, cur, buf = {}, None, []
    with open(path) as fh:
        for line in fh:
            line = line.rstrip("\n")
            if line.startswith(">"):
                if cur is not None:
                    recs[cur] = "".join(buf)
                cur, buf = line[1:].strip(), []
            elif cur is not None:
                buf.append(line.strip())
    if cur is not None:
        recs[cur] = "".join(buf)
    return {k: v.upper() for k, v in recs.items()}


def load_reference(path: str | Path, seqid: Optional[str] = None) -> str:
    recs = read_fasta(path)
    if seqid and seqid in recs:
        return recs[seqid]
    for k, v in recs.items():
        if any(a in k for a in ("NC_000962.3", "NC_000962")):
            return v
    return next(iter(recs.values()))


@dataclass
class Variant:
    chrom: str
    pos: int          # 1-based
    ref: str
    alt: str
    filt: str = "."
    qual: Optional[float] = None
    gt: Optional[str] = None
    frs: Optional[float] = None
    dp: Optional[int] = None


def parse_vcf(path: str | Path) -> List[Variant]:
    out: List[Variant] = []
    with open(path) as fh:
        for line in fh:
            if not line or line.startswith("#"):
                continue
            f = line.rstrip("\n").split("\t")
            if len(f) < 8:
                continue
            chrom, pos, _id, ref, alt, qual, filt, _info = f[:8]
            gt = frs = None
            dp = None
            if len(f) >= 10:
                keys = f[8].split(":")
                vals = f[9].split(":")

                def _field(name: str):
                    if name in keys and keys.index(name) < len(vals):
                        return vals[keys.index(name)]
                    return None

                gt = _field("GT")
                try:
                    frs = float(_field("FRS"))
                except (TypeError, ValueError):
                    frs = None
                try:
                    dp = int(_field("DP"))
                except (TypeError, ValueError):
                    dp = None
            try:
                q = float(qual)
            except (TypeError, ValueError):
                q = None
            out.append(Variant(chrom, int(pos), ref.upper(), alt.upper(), filt, q, gt,
                               frs, dp))
    return out


def _pick_alt_index(alt_field: str, gt: Optional[str]) -> Optional[int]:
    alts = alt_field.split(",")
    if gt is None or gt == "":
        return 0 if alts and alts[0] not in (".", "") else None
    idxs = []
    for tok in re.split(r"[|/]", gt):
        tok = tok.strip()
        if tok in (".", ""):
            idxs.append(None)
        else:
            try:
                idxs.append(int(tok))
            except ValueError:
                idxs.append(None)
    if not idxs:
        return None
    called = [i for i in idxs if i is not None]
    if not called:
        return None                     # ./.
    if all(i == 0 for i in called):
        return None
    for i in called:
        if i > 0:
            return min(i - 1, len(alts) - 1)
    return None


@dataclass
class VariantStats:
    applied_snv: int = 0
    applied_mnv: int = 0
    applied_del: int = 0
    skipped_insertion: int = 0
    skipped_symbolic: int = 0
    skipped_filter: int = 0
    skipped_qual: int = 0
    skipped_ref_gt: int = 0
    skipped_unknown_gt: int = 0
    skipped_big_del: int = 0
    ref_mismatch: int = 0
    other_chrom: int = 0
    skipped_frs: int = 0
    skipped_dp: int = 0
    deletions: List[Tuple[int, int]] = field(default_factory=list)   # (start0, end0) inclusive
    substitutions: List[Tuple[int, str, str]] = field(default_factory=list)  # (pos0, ref, alt)


def variants_to_base_map(
    variants: Iterable[Variant],
    reference: str,
    *,
    min_qual: Optional[float] = None,
    require_pass: bool = False,
    min_frs: Optional[float] = None,
    min_dp: Optional[int] = None,
    accepted_seqids: Optional[Sequence[str]] = None,
    max_del_len: Optional[int] = None,
) -> Tuple[Dict[int, Optional[str]], VariantStats]:
    st = VariantStats()
    base_map: Dict[int, Optional[str]] = {}

    alias = set(accepted_seqids) if accepted_seqids else set(SEQID_ALIASES[0])
    for v in variants:
        if v.chrom not in alias and not any(v.chrom in a for a in SEQID_ALIASES):
            st.other_chrom += 1
            continue
        if require_pass and v.filt not in ("PASS", ".", ""):
            st.skipped_filter += 1
            continue
        if min_qual is not None and (v.qual is None or v.qual < min_qual):
            st.skipped_qual += 1
            continue
        if min_frs is not None and (v.frs is None or v.frs < min_frs):
            st.skipped_frs += 1
            continue
        if min_dp is not None and (v.dp is None or v.dp < min_dp):
            st.skipped_dp += 1
            continue

        alt_idx = _pick_alt_index(v.alt, v.gt)
        if alt_idx is None:
            if v.gt and set(re.split(r"[|/]", v.gt)) <= {"0"}:
                st.skipped_ref_gt += 1
            else:
                st.skipped_unknown_gt += 1
            continue
        alt = v.alt.split(",")[alt_idx]
        if alt in (".", "") or alt.startswith("<") or alt in ("*",):
            st.skipped_symbolic += 1
            continue

        p0 = v.pos - 1
        if reference[p0:p0 + len(v.ref)] != v.ref:
            st.ref_mismatch += 1
            continue

        if len(v.ref) == len(alt) == 1:
            base_map[p0] = alt
            st.applied_snv += 1
            st.substitutions.append((p0, v.ref, alt))
        elif len(v.ref) == len(alt) > 1:
            for k, (r, a) in enumerate(zip(v.ref, alt)):
                if r != a:
                    base_map[p0 + k] = a
            st.applied_mnv += 1
            st.substitutions.append((p0, v.ref, alt))
        elif len(v.ref) > len(alt):
            if max_del_len is not None and len(v.ref) > max_del_len:
                st.skipped_big_del += 1
                continue
            for k in range(len(alt), len(v.ref)):
                base_map[p0 + k] = None
            st.applied_del += 1
            st.deletions.append((p0 + len(alt), p0 + len(v.ref) - 1))
        else:
            st.skipped_insertion += 1
    return base_map, st


# --------------------------------------------------------------------------- #
# --------------------------------------------------------------------------- #
def encode_locus_strings(
    reference: str,
    base_map: Dict[int, Optional[str]],
    spec: LocusSpec,
) -> List[str]:
    outs: List[str] = []
    for l, _name in enumerate(spec.locus):
        w = int(spec.width[l])
        col = spec.coords[:w, l]
        chars = []
        for j in range(w):
            c = int(col[j])
            if c == 0:
                chars.append(GAP_CHAR)
                continue
            b = base_map.get(c, reference[c])
            chars.append(b if (b is not None and b in ACGT) else GAP_CHAR)
        outs.append("".join(chars))
    return outs


def one_hot_locus(seq: str, n_cols: int) -> np.ndarray:
    out = np.zeros((5, n_cols), dtype=np.float32)
    for j, ch in enumerate(seq):
        ci = BASE_TO_COLUMN.get(ch)
        if ci is None:
            raise ValueError(f"invalid character {ch!r} at column {j}")
        out[ci, j] = 1.0
    return out


def build_X(locus_strings: Sequence[str], spec: LocusSpec) -> np.ndarray:
    if len(locus_strings) != spec.n_loci:
        raise ValueError(f"expected {spec.n_loci} locus strings, got {len(locus_strings)}")
    X = np.zeros((1, 5, spec.n_cols, spec.n_loci), dtype=np.float32)
    for l, s in enumerate(locus_strings):
        X[0, :, :, l] = one_hot_locus(s, spec.n_cols)
    return X


def X_to_locus_strings(X: np.ndarray, spec: LocusSpec) -> List[str]:
    outs = []
    for l in range(spec.n_loci):
        w = int(spec.width[l])
        ch = X[0, :, :w, l].argmax(axis=0)
        any_on = X[0, :, :w, l].sum(axis=0) > 0
        inv = {v: k for k, v in BASE_TO_COLUMN.items()}
        outs.append("".join(inv[int(ch[j])] if any_on[j] else "\x00" for j in range(w)))
    return outs


def locus_string_to_fasta(spec: LocusSpec, strings: Sequence[str],
                          out_dir: str | Path, isolate: str) -> List[Path]:
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    written = []
    for l, name in enumerate(spec.locus):
        p = out_dir / f"{name}.fasta"
        safe = name.replace("/", "_")
        with open(p, "w") as fh:
            fh.write(f">{isolate}\n")
            s = strings[l]
            for i in range(0, len(s), 60):
                fh.write(s[i:i + 60] + "\n")
        written.append(p)
    return written

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Tuple

import urllib.parse


def _parse_gff_attributes(attr: str) -> Dict[str, str]:
    out: Dict[str, str] = {}
    for part in attr.split(";"):
        part = part.strip()
        if not part:
            continue
        if "=" not in part:
            continue
        k, v = part.split("=", 1)
        k = k.strip()
        v = urllib.parse.unquote(v.strip())
        if k:
            out[k] = v
    return out


def revcomp(seq: str) -> str:
    comp = str.maketrans("ACGTNacgtn", "TGCANtgcan")
    return seq.translate(comp)[::-1]


_CODON_TABLE_STD: Dict[str, str] = {
    # U (RNA) not used; DNA codons.
    "TTT": "F",
    "TTC": "F",
    "TTA": "L",
    "TTG": "L",
    "TCT": "S",
    "TCC": "S",
    "TCA": "S",
    "TCG": "S",
    "TAT": "Y",
    "TAC": "Y",
    "TAA": "*",
    "TAG": "*",
    "TGT": "C",
    "TGC": "C",
    "TGA": "*",
    "TGG": "W",
    "CTT": "L",
    "CTC": "L",
    "CTA": "L",
    "CTG": "L",
    "CCT": "P",
    "CCC": "P",
    "CCA": "P",
    "CCG": "P",
    "CAT": "H",
    "CAC": "H",
    "CAA": "Q",
    "CAG": "Q",
    "CGT": "R",
    "CGC": "R",
    "CGA": "R",
    "CGG": "R",
    "ATT": "I",
    "ATC": "I",
    "ATA": "I",
    "ATG": "M",
    "ACT": "T",
    "ACC": "T",
    "ACA": "T",
    "ACG": "T",
    "AAT": "N",
    "AAC": "N",
    "AAA": "K",
    "AAG": "K",
    "AGT": "S",
    "AGC": "S",
    "AGA": "R",
    "AGG": "R",
    "GTT": "V",
    "GTC": "V",
    "GTA": "V",
    "GTG": "V",
    "GCT": "A",
    "GCC": "A",
    "GCA": "A",
    "GCG": "A",
    "GAT": "D",
    "GAC": "D",
    "GAA": "E",
    "GAG": "E",
    "GGT": "G",
    "GGC": "G",
    "GGA": "G",
    "GGG": "G",
}

_AA3: Dict[str, str] = {
    "A": "Ala",
    "C": "Cys",
    "D": "Asp",
    "E": "Glu",
    "F": "Phe",
    "G": "Gly",
    "H": "His",
    "I": "Ile",
    "K": "Lys",
    "L": "Leu",
    "M": "Met",
    "N": "Asn",
    "P": "Pro",
    "Q": "Gln",
    "R": "Arg",
    "S": "Ser",
    "T": "Thr",
    "V": "Val",
    "W": "Trp",
    "Y": "Tyr",
    "*": "Ter",
}


def translate_codon(codon: str) -> Optional[str]:
    codon_u = codon.upper().replace("U", "T")
    if len(codon_u) != 3 or any(c not in "ACGT" for c in codon_u):
        return None
    return _CODON_TABLE_STD.get(codon_u)


@dataclass(frozen=True)
class Transcript:
    seqid: str
    start_1based: int
    end_1based: int
    strand: str
    locus_tag: str
    gene: str
    protein_id: str
    transl_table: Optional[int]

    @property
    def cds_len(self) -> int:
        return self.end_1based - self.start_1based + 1


class TranscriptIndex:
    def __init__(self, *, transcripts: List[Transcript], bin_size: int = 2000):
        self.transcripts = transcripts
        self.bin_size = int(bin_size)
        self._bins: Dict[int, List[int]] = {}
        self._by_gene: Dict[Tuple[str, str], Transcript] = {}
        self._by_locus: Dict[Tuple[str, str], Transcript] = {}
        for idx, tx in enumerate(transcripts):
            b0 = (tx.start_1based - 1) // self.bin_size
            b1 = (tx.end_1based - 1) // self.bin_size
            for b in range(b0, b1 + 1):
                self._bins.setdefault(b, []).append(idx)

            if tx.gene:
                self._by_gene.setdefault((tx.seqid, tx.gene.strip().lower()), tx)
            if tx.locus_tag:
                self._by_locus.setdefault((tx.seqid, tx.locus_tag.strip().lower()), tx)

    def find_cds_covering(self, pos_1based: int, *, seqid: str) -> Optional[Transcript]:
        b = (pos_1based - 1) // self.bin_size
        for idx in self._bins.get(b, []):
            tx = self.transcripts[idx]
            if tx.seqid != seqid:
                continue
            if tx.start_1based <= pos_1based <= tx.end_1based and tx.strand in {"+", "-"}:
                return tx
        return None

    def find_by_name(self, name: str, *, seqid: str) -> Optional[Transcript]:
        key = (seqid, str(name).strip().lower())
        tx = self._by_gene.get(key)
        if tx is not None:
            return tx
        return self._by_locus.get(key)

    def find_all_by_names(self, names: Iterable[str], *, seqid: str) -> List[Transcript]:
        """Return transcripts matching any gene/locus name, preserving input order."""
        out: List[Transcript] = []
        seen: set[Tuple[str, int, int, str]] = set()
        for name in names:
            tx = self.find_by_name(name, seqid=seqid)
            if tx is None:
                continue
            key = (tx.seqid, tx.start_1based, tx.end_1based, tx.locus_tag or tx.gene)
            if key in seen:
                continue
            seen.add(key)
            out.append(tx)
        return out


def _split_genegrid_candidates(genegrid: Optional[str]) -> List[str]:
    gg = str(genegrid or "").strip()
    if not gg:
        return []
    parts = [p.strip() for p in gg.split("-") if p.strip()]
    # Try exact, then components
    out = [gg]
    for p in parts:
        if p not in out:
            out.append(p)
    return out


def load_cds_transcripts_from_gff(*, gff_path: Path, seqid: str) -> List[Transcript]:
    transcripts: List[Transcript] = []
    with open(gff_path, "r", encoding="utf-8", errors="ignore") as f:
        for raw in f:
            line = raw.strip()
            if not line or line.startswith("#"):
                continue
            parts = line.split("\t")
            if len(parts) < 9:
                continue
            s_seqid, _source, ftype, start_s, end_s, _score, strand, _phase, attr = parts
            if s_seqid != seqid:
                continue
            if ftype != "CDS":
                continue
            try:
                start = int(start_s)
                end = int(end_s)
            except Exception:
                continue
            attrs = _parse_gff_attributes(attr)
            locus_tag = attrs.get("locus_tag", "")
            gene = attrs.get("gene", "")
            protein_id = attrs.get("protein_id", "")
            transl_table = None
            if "transl_table" in attrs:
                try:
                    transl_table = int(attrs["transl_table"])
                except Exception:
                    transl_table = None
            if not locus_tag:
                continue
            transcripts.append(
                Transcript(
                    seqid=s_seqid,
                    start_1based=start,
                    end_1based=end,
                    strand=strand,
                    locus_tag=locus_tag,
                    gene=gene,
                    protein_id=protein_id,
                    transl_table=transl_table,
                )
            )
    return transcripts


@dataclass(frozen=True)
class VariantNorm:
    # Normalized VCF-like representation on genome (1-based)
    kind: str  # 'snv'|'del'|'ins'|'delins'
    g_start_1based: int
    g_end_1based: int
    ref: str
    alt: str
    # For insertion, the inserted sequence (genome orientation)
    ins_seq: str
    # For insertion, left/right are the two flanking bases positions (1-based)
    ins_left_1based: int
    ins_right_1based: int


def normalize_vcf_like(pos_1based: int, ref: str, alt: str) -> VariantNorm:
    ref_u = ref.upper()
    alt_u = alt.upper()

    cp = 0
    lim = min(len(ref_u), len(alt_u))
    while cp < lim and ref_u[cp] == alt_u[cp]:
        cp += 1

    rs = ref_u[cp:]
    als = alt_u[cp:]
    cs = 0
    lim2 = min(len(rs), len(als))
    while cs < lim2 and rs and als and rs[-(cs + 1)] == als[-(cs + 1)]:
        cs += 1

    ref_core = ref_u[cp : (len(ref_u) - cs) if cs else len(ref_u)]
    alt_core = alt_u[cp : (len(alt_u) - cs) if cs else len(alt_u)]

    start = pos_1based + cp
    end = pos_1based + len(ref_u) - cs - 1

    if ref_core and alt_core and len(ref_core) == 1 and len(alt_core) == 1 and start == end:
        return VariantNorm(
            kind="snv",
            g_start_1based=start,
            g_end_1based=end,
            ref=ref_core,
            alt=alt_core,
            ins_seq="",
            ins_left_1based=0,
            ins_right_1based=0,
        )

    if ref_core and not alt_core:
        return VariantNorm(
            kind="del",
            g_start_1based=start,
            g_end_1based=end,
            ref=ref_core,
            alt="",
            ins_seq="",
            ins_left_1based=0,
            ins_right_1based=0,
        )

    if not ref_core and alt_core:
        left = start - 1
        right = start
        return VariantNorm(
            kind="ins",
            g_start_1based=start,
            g_end_1based=start,
            ref="",
            alt=alt_core,
            ins_seq=alt_core,
            ins_left_1based=left,
            ins_right_1based=right,
        )

    return VariantNorm(
        kind="delins",
        g_start_1based=start,
        g_end_1based=end,
        ref=ref_core,
        alt=alt_core,
        ins_seq="",
        ins_left_1based=0,
        ins_right_1based=0,
    )


def gpos_to_cpos(tx: Transcript, gpos_1based: int) -> Optional[int]:
    if not (tx.start_1based <= gpos_1based <= tx.end_1based):
        return None
    if tx.strand == "+":
        return gpos_1based - tx.start_1based + 1
    if tx.strand == "-":
        return tx.end_1based - gpos_1based + 1
    return None


def gpos_to_cpos_hgvs(tx: Transcript, gpos_1based: int, *, genome_len: Optional[int] = None) -> Optional[str]:
    """Return HGVS cDNA coordinate string for a genomic position.

    - within CDS: "1", "2", ...
    - upstream of CDS start (5' UTR/promoter side): "-N" (HGVS c.-N)
    - downstream of CDS end (3' UTR): "*N" (HGVS c.*N)
    """
    g_raw = int(gpos_1based)

    gl = int(genome_len) if genome_len else None
    g = ((g_raw - 1) % gl) + 1 if gl and gl > 0 else g_raw

    # Within CDS
    if tx.start_1based <= g <= tx.end_1based:
        if tx.strand == "+":
            return str(g - tx.start_1based + 1)
        if tx.strand == "-":
            return str(tx.end_1based - g + 1)
        return None

    if tx.strand == "+":
        if gl:
            # Choose the shorter circular distance to decide upstream vs downstream
            upstream_dist = (tx.start_1based - g) if g < tx.start_1based else (tx.start_1based + (gl - g))
            downstream_dist = (g - tx.end_1based) if g > tx.end_1based else ((gl - tx.end_1based) + g)
            if upstream_dist <= downstream_dist:
                return f"-{upstream_dist}"
            return f"*{downstream_dist}"
        # Linear fallback
        if g < tx.start_1based:
            return f"-{tx.start_1based - g}"
        return f"*{g - tx.end_1based}"

    if tx.strand == "-":
        # On '-' strand, c.1 corresponds to tx.end_1based.
        if gl:
            upstream_dist = (g - tx.end_1based) if g > tx.end_1based else ((gl - tx.end_1based) + g)
            downstream_dist = (tx.start_1based - g) if g < tx.start_1based else (tx.start_1based + (gl - g))
            if upstream_dist <= downstream_dist:
                return f"-{upstream_dist}"
            return f"*{downstream_dist}"
        # Linear fallback
        if g > tx.end_1based:
            return f"-{g - tx.end_1based}"
        return f"*{tx.start_1based - g}"

    return None


def _tx_rank(tx: Transcript, gpos_1based: int) -> int:
    # Increasing rank follows transcript orientation.
    return int(gpos_1based) if tx.strand == "+" else -int(gpos_1based)


def build_hgvs_c(*, tx: Transcript, var: VariantNorm) -> Optional[str]:
    tx_id = (tx.gene or tx.locus_tag).strip()
    if not tx_id:
        return None

    if var.kind == "snv":
        cpos = gpos_to_cpos_hgvs(tx, var.g_start_1based, genome_len=None)
        if not cpos:
            return None
        ref = var.ref
        alt = var.alt
        if tx.strand == "-":
            ref = revcomp(ref)
            alt = revcomp(alt)
        return f"{tx_id}:c.{cpos}{ref}>{alt}"

    if var.kind == "del":
        c1 = gpos_to_cpos_hgvs(tx, var.g_start_1based, genome_len=None)
        c2 = gpos_to_cpos_hgvs(tx, var.g_end_1based, genome_len=None)
        if not c1 or not c2:
            return None
        r1 = _tx_rank(tx, var.g_start_1based)
        r2 = _tx_rank(tx, var.g_end_1based)
        c_start, c_end = (c1, c2) if r1 <= r2 else (c2, c1)
        if c_start == c_end:
            return f"{tx_id}:c.{c_start}del"
        return f"{tx_id}:c.{c_start}_{c_end}del"

    if var.kind == "ins":
        # insertion between left and right genomic positions
        if var.ins_left_1based <= 0 or var.ins_right_1based <= 0:
            return None
        c_left = gpos_to_cpos_hgvs(tx, var.ins_left_1based, genome_len=None)
        c_right = gpos_to_cpos_hgvs(tx, var.ins_right_1based, genome_len=None)
        if not c_left or not c_right:
            return None
        r1 = _tx_rank(tx, var.ins_left_1based)
        r2 = _tx_rank(tx, var.ins_right_1based)
        c_start, c_end = (c_left, c_right) if r1 <= r2 else (c_right, c_left)
        ins_seq = var.ins_seq
        if tx.strand == "-":
            ins_seq = revcomp(ins_seq)
        return f"{tx_id}:c.{c_start}_{c_end}ins{ins_seq}"

    if var.kind == "delins":
        c1 = gpos_to_cpos_hgvs(tx, var.g_start_1based, genome_len=None)
        c2 = gpos_to_cpos_hgvs(tx, var.g_end_1based, genome_len=None)
        if not c1 or not c2:
            return None
        r1 = _tx_rank(tx, var.g_start_1based)
        r2 = _tx_rank(tx, var.g_end_1based)
        c_start, c_end = (c1, c2) if r1 <= r2 else (c2, c1)
        alt = var.alt
        if tx.strand == "-":
            alt = revcomp(alt)
        if c_start == c_end:
            return f"{tx_id}:c.{c_start}delins{alt}"
        return f"{tx_id}:c.{c_start}_{c_end}delins{alt}"

    return None


def get_cds_seq(*, genome_seq: str, tx: Transcript) -> str:
    # genome_seq is 0-based string
    seq = genome_seq[tx.start_1based - 1 : tx.end_1based]
    if tx.strand == "-":
        return revcomp(seq)
    return seq


def build_hgvs_p_for_snv(*, genome_seq: str, tx: Transcript, var: VariantNorm) -> Optional[str]:
    if var.kind != "snv":
        return None
    cpos = gpos_to_cpos(tx, var.g_start_1based)
    if cpos is None:
        return None

    cds = get_cds_seq(genome_seq=genome_seq, tx=tx)
    if cpos < 1 or cpos > len(cds):
        return None

    ref_base = var.ref
    alt_base = var.alt
    if tx.strand == "-":
        ref_base = revcomp(ref_base)
        alt_base = revcomp(alt_base)

    idx0 = cpos - 1
    codon_start = (idx0 // 3) * 3
    if codon_start + 3 > len(cds):
        return None

    codon_ref = cds[codon_start : codon_start + 3]
    if any(b not in "ACGT" for b in codon_ref):
        return "p.?"

    offset = idx0 % 3
    if codon_ref[offset] != ref_base:
        # reference mismatch; still try but mark unknown
        return "p.?"

    codon_alt_list = list(codon_ref)
    codon_alt_list[offset] = alt_base
    codon_alt = "".join(codon_alt_list)

    aa_ref = translate_codon(codon_ref)
    aa_alt = translate_codon(codon_alt)
    if aa_ref is None or aa_alt is None:
        return "p.?"

    aa_pos = (idx0 // 3) + 1

    if aa_ref == aa_alt:
        return "p.="

    aa_ref3 = _AA3.get(aa_ref)
    aa_alt3 = _AA3.get(aa_alt)
    if not aa_ref3 or not aa_alt3:
        return "p.?"

    return f"p.{aa_ref3}{aa_pos}{aa_alt3}"


def build_tx_index(*, gff_path: Path, seqid: str, bin_size: int = 2000) -> TranscriptIndex:
    txs = load_cds_transcripts_from_gff(gff_path=gff_path, seqid=seqid)
    return TranscriptIndex(transcripts=txs, bin_size=bin_size)


def _resolve_tx_for_genegrid_position(
    tx_index: TranscriptIndex,
    *,
    genegrid: Optional[str],
    seqid: str,
    pos_1based: int,
) -> Optional[Transcript]:
    """Resolve the best transcript for a GeneGrid member at a genomic position.

    Composite GeneGrid labels such as A-B-C are input-space regions, not gene
    labels.  For annotation we first ask whether the variant is actually inside
    one of the member CDS intervals.  This prevents an in-gene variant in a later
    member from being represented as c.-/c.* relative to the first member.
    """
    candidates = _split_genegrid_candidates(genegrid)
    txs = tx_index.find_all_by_names(candidates, seqid=seqid)

    covering = [tx for tx in txs if tx.start_1based <= int(pos_1based) <= tx.end_1based]
    if covering:
        # Prefer the narrowest covering CDS, then a deterministic name/order key.
        return sorted(
            covering,
            key=lambda tx: (tx.end_1based - tx.start_1based, tx.start_1based, tx.locus_tag or tx.gene),
        )[0]

    if txs:
        # No member CDS contains the coordinate: keep legacy promoter/downstream
        # behavior, but make the fallback deterministic by distance.
        pos = int(pos_1based)
        return sorted(
            txs,
            key=lambda tx: (
                0 if tx.start_1based <= pos <= tx.end_1based else min(abs(pos - tx.start_1based), abs(pos - tx.end_1based)),
                tx.start_1based,
                tx.locus_tag or tx.gene,
            ),
        )[0]

    return tx_index.find_cds_covering(int(pos_1based), seqid=seqid)


def annotate_variant_cp(
    *,
    tx_index: TranscriptIndex,
    genome_seq: str,
    seqid: str,
    genegrid: Optional[str] = None,
    pos_1based: int,
    ref: str,
    alt: str,
) -> Tuple[Optional[Transcript], Optional[str], Optional[str]]:
    var = normalize_vcf_like(pos_1based, ref, alt)
    genome_len = len(genome_seq) if genome_seq else None

    # 1) Prefer resolving by GeneGrid member that actually covers the variant.
    # Composite GeneGrid names define input regions; mutation labels should use
    # the concrete member gene whenever the coordinate falls inside one.
    tx: Optional[Transcript] = _resolve_tx_for_genegrid_position(
        tx_index,
        genegrid=genegrid,
        seqid=seqid,
        pos_1based=var.g_start_1based,
    )

    # 2) Fallback to interval lookup (coding only)
    if tx is None:
        tx = tx_index.find_cds_covering(var.g_start_1based, seqid=seqid)
    if tx is None:
        return None, None, None

    # Compute hgvs_c with circular-awareness when genome length is known
    tx_id = (tx.gene or tx.locus_tag).strip()
    hgvs_c: Optional[str] = None
    if tx_id:
        if var.kind == "snv":
            cpos = gpos_to_cpos_hgvs(tx, var.g_start_1based, genome_len=genome_len)
            if cpos:
                ref_b = var.ref
                alt_b = var.alt
                if tx.strand == "-":
                    ref_b = revcomp(ref_b)
                    alt_b = revcomp(alt_b)
                hgvs_c = f"{tx_id}:c.{cpos}{ref_b}>{alt_b}"
        elif var.kind == "del":
            c1 = gpos_to_cpos_hgvs(tx, var.g_start_1based, genome_len=genome_len)
            c2 = gpos_to_cpos_hgvs(tx, var.g_end_1based, genome_len=genome_len)
            if c1 and c2:
                r1 = _tx_rank(tx, var.g_start_1based)
                r2 = _tx_rank(tx, var.g_end_1based)
                c_start, c_end = (c1, c2) if r1 <= r2 else (c2, c1)
                hgvs_c = f"{tx_id}:c.{c_start}del" if c_start == c_end else f"{tx_id}:c.{c_start}_{c_end}del"
        elif var.kind == "ins":
            if var.ins_left_1based > 0 and var.ins_right_1based > 0:
                c_left = gpos_to_cpos_hgvs(tx, var.ins_left_1based, genome_len=genome_len)
                c_right = gpos_to_cpos_hgvs(tx, var.ins_right_1based, genome_len=genome_len)
                if c_left and c_right:
                    r1 = _tx_rank(tx, var.ins_left_1based)
                    r2 = _tx_rank(tx, var.ins_right_1based)
                    c_start, c_end = (c_left, c_right) if r1 <= r2 else (c_right, c_left)
                    ins_seq = var.ins_seq
                    if tx.strand == "-":
                        ins_seq = revcomp(ins_seq)
                    hgvs_c = f"{tx_id}:c.{c_start}_{c_end}ins{ins_seq}"
        elif var.kind == "delins":
            c1 = gpos_to_cpos_hgvs(tx, var.g_start_1based, genome_len=genome_len)
            c2 = gpos_to_cpos_hgvs(tx, var.g_end_1based, genome_len=genome_len)
            if c1 and c2:
                r1 = _tx_rank(tx, var.g_start_1based)
                r2 = _tx_rank(tx, var.g_end_1based)
                c_start, c_end = (c1, c2) if r1 <= r2 else (c2, c1)
                alt_s = var.alt
                if tx.strand == "-":
                    alt_s = revcomp(alt_s)
                hgvs_c = (
                    f"{tx_id}:c.{c_start}delins{alt_s}"
                    if c_start == c_end
                    else f"{tx_id}:c.{c_start}_{c_end}delins{alt_s}"
                )
    hgvs_p = build_hgvs_p_for_snv(genome_seq=genome_seq, tx=tx, var=var)
    if hgvs_p is None and var.kind != "snv":
        hgvs_p = "p.?"
    return tx, hgvs_c, hgvs_p

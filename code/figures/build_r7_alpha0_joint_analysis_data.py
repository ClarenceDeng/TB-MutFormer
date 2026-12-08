#!/usr/bin/env python3
"""Build the joint all-data interpretability payload for the final model.

Rationale (Scheme A, joint analysis):
  PRJEB2138 stays an *independent external test set* for performance
  evaluation — its samples never enter training, model selection, or
  threshold/candidate-rule fitting. After the model is frozen, we run the
  interpretability analysis ONCE over a joint corpus of development samples
  + PRJEB2138 external samples so carrier counts and mutation/combination
  statistics are computed together, not as two separate analyze runs.

  Each strain is tagged with a `cohort` / `cohort_role` field so the joint
  tables remain auditable and cohort sensitivity can be derived from the same
  per-strain outputs. Nothing in this script touches the training
  analysis_data, split_records, final_result.csv, or the frozen checkpoints.

Inputs per drug:
  - internal payload: experiments/r7_noWHOweight_alpha0_0712/fullaf/
        analysis_data/<DRUG>/final/analysis_data_alpha0_noaux_mic010_fulltrain_fixed20ep.pth
  - external labels:  data/final_result_external_PRJEB2138.csv
  - external samples: data/final_processed_input_rebuilt/samples
  - frozen final checkpoint (single match per drug under fullaf/model_weights/)

Outputs per drug:
  - joint_analysis_data/<DRUG>/analysis_data_joint_dev_plus_PRJEB2138_alpha0.pth
  - joint_analysis_data/<DRUG>/joint_analysis_manifest.json
  - joint_split_records/<DRUG>_final_split.csv   (strain_id, label, lineage, cohort)
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
import torch

ROOT = Path(__file__).resolve().parents[2]
for _code_dir in (ROOT / "code" / "tbmutformer", ROOT / "code" / "analysis"):
    if str(_code_dir) not in sys.path:
        sys.path.insert(0, str(_code_dir))

from predict import build_strains_from_labels  # noqa: E402

DATA_ROOT = ROOT / "data"
EXP = ROOT / "models" / "fullaf"
EXT_LABEL_CSV = DATA_ROOT / "final_result_external_PRJEB2138.csv"
PROCESSED_ROOT = DATA_ROOT / "final_processed_input_rebuilt"
DATA_DIR = PROCESSED_ROOT / "samples"

INTERNAL_ANALYSIS_DATA_PATTERN = (
    "analysis_data/analysis_data_alpha0_noaux_mic010_fulltrain_fixed20ep.pth"
)

DEV_COHORT = "development"
DEV_ROLE = "model_development"
EXT_COHORT = "external_PRJEB2138"
EXT_ROLE = "independent_external_test"

DRUGS = ["AMK", "CPM", "EMB", "INH", "LFX", "MFX", "OFX", "PZA", "RIF", "SM"]


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _find_checkpoint(drug: str) -> Path:
    candidates = sorted(EXP.glob(f"model_weights/{drug}_final_*_alpha0_*.pth"))
    candidates = [p for p in candidates if "_fold" not in p.stem]
    if len(candidates) != 1:
        raise RuntimeError(f"expected exactly 1 final checkpoint for {drug}, found {len(candidates)}: {candidates}")
    return candidates[0]


def _find_internal_payload(drug: str) -> Path:
    pattern = f"analysis_data/{drug}/final/analysis_data_alpha0_noaux_mic010_fulltrain_fixed20ep.pth"
    p = EXP / pattern
    if not p.is_file():
        raise FileNotFoundError(f"internal analysis_data not found: {p}")
    return p


def _build_external_strains(drug: str) -> List[Dict[str, Any]]:
    """Build PRJEB2138 external strain dicts with the frozen model's tokenizer."""
    model_config_path = EXP / "model_config.json"
    model_config: Optional[Dict[str, Any]] = None
    if model_config_path.is_file():
        with open(model_config_path, "r", encoding="utf-8") as f:
            model_config = json.load(f)
    strains = build_strains_from_labels(
        label_files=[str(EXT_LABEL_CSV)],
        data_dirs=[str(DATA_DIR)],
        processed_root=PROCESSED_ROOT,
        result_column=drug,
        canonical_abbr=drug,
        model_config=model_config,
        sparse_gene_max_tokens=512,
        max_samples=None,
        mutation_af_min=None,
        mutation_af_filter_missing=None,
    )
    return strains


def _tag_strains(strains: List[Dict[str, Any]], cohort: str, role: str) -> List[Dict[str, Any]]:
    out = []
    for s in strains:
        s = dict(s)
        s["cohort"] = cohort
        s["cohort_role"] = role
        # External strains were built without MIC/aux fields; give consistent defaults.
        s.setdefault("mic_available", False)
        s.setdefault("mic_log2", None)
        s.setdefault("mic_value", None)
        out.append(s)
    return out


def _check_id_overlap(internal_ids: set, external_ids: set) -> None:
    overlap = internal_ids & external_ids
    if overlap:
        raise RuntimeError(
            f"strain-id overlap between development and external PRJEB2138 ({len(overlap)} ids); refusing to merge"
        )


def _external_rs_counts(strains: List[Dict[str, Any]]) -> Tuple[int, int, int]:
    n_s = sum(1 for s in strains if s.get("label") == 0)
    n_r = sum(1 for s in strains if s.get("label") == 1)
    return n_s, n_r, int(len(strains) - n_s - n_r)


def build_one(drug: str, *, max_strains: int = 0) -> Dict[str, Any]:
    internal_path = _find_internal_payload(drug)
    ckpt = _find_checkpoint(drug)

    print(f"[{drug}] loading internal payload: {internal_path}", flush=True)
    payload = torch.load(str(internal_path), map_location="cpu", weights_only=False)
    if not isinstance(payload, dict):
        raise RuntimeError(f"internal analysis_data is not a dict: {internal_path}")
    internal_strains = list(payload.get("all_strains_data", []) or [])
    if not internal_strains:
        raise RuntimeError(f"internal analysis_data has empty all_strains_data: {internal_path}")

    print(f"[{drug}] building external PRJEB2138 strains...", flush=True)
    external_strains = _build_external_strains(drug)
    print(f"[{drug}] external strains built: {len(external_strains)}", flush=True)
    if not external_strains:
        raise RuntimeError(f"no PRJEB2138 strains could be built for {drug}")

    if int(max_strains) > 0:
        external_strains = external_strains[: int(max_strains)]

    internal_ids = {str(s.get("strain_id")) for s in internal_strains}
    external_ids = {str(s.get("strain_id")) for s in external_strains}
    _check_id_overlap(internal_ids, external_ids)

    internal_strains = _tag_strains(internal_strains, DEV_COHORT, DEV_ROLE)
    external_strains = _tag_strains(external_strains, EXT_COHORT, EXT_ROLE)

    joint_strains = internal_strains + external_strains
    joint_ids = [str(s.get("strain_id")) for s in joint_strains]
    if len(set(joint_ids)) != len(joint_ids):
        raise RuntimeError(f"duplicate strain ids after merge for {drug}")

    n_s_ext, n_r_ext, n_i_ext = _external_rs_counts(external_strains)

    # ── joint payload ──
    joint_payload = dict(payload)
    joint_payload["all_strains_data"] = joint_strains
    # split_by_strain stays as the internal training split; joint analysis runs split=all.
    joint_payload["cohort_by_strain"] = {str(s["strain_id"]): s["cohort"] for s in joint_strains}
    joint_payload["cohort_role_by_strain"] = {str(s["strain_id"]): s["cohort_role"] for s in joint_strains}
    joint_payload["joint_source"] = {
        "development_payload": str(internal_path),
        "external_labels": str(EXT_LABEL_CSV),
        "external_samples_dir": str(DATA_DIR),
        "checkpoint": str(ckpt),
        "built_at": datetime.now().isoformat(timespec="seconds"),
    }

    out_dir = EXP / "joint_analysis_data" / drug
    out_dir.mkdir(parents=True, exist_ok=True)
    joint_path = out_dir / "analysis_data_joint_dev_plus_PRJEB2138_alpha0.pth"
    print(f"[{drug}] saving joint payload ({len(joint_strains)} strains): {joint_path}", flush=True)
    torch.save(joint_payload, str(joint_path))

    # ── joint split records (used by analyze_noval / candidate stats) ──
    split_dir = EXP / "joint_split_records"
    split_dir.mkdir(parents=True, exist_ok=True)
    split_rows = []
    for s in joint_strains:
        split_rows.append(
            {
                "strain_id": str(s.get("strain_id")),
                "label": int(s.get("label", 2)),
                "lineage": int(s.get("lineage", 0)),
                "cohort": str(s.get("cohort", DEV_COHORT)),
                "split": "all",
            }
        )
    split_df = pd.DataFrame(split_rows)
    split_path = split_dir / f"{drug}_final_split.csv"
    split_df.to_csv(split_path, index=False, encoding="utf-8-sig")

    # ── manifest ──
    manifest = {
        "drug": drug,
        "built_at": datetime.now().isoformat(timespec="seconds"),
        "checkpoint": str(ckpt),
        "checkpoint_sha256": _sha256_file(ckpt),
        "model_config": str(EXP / "model_config.json"),
        "cohort_definitions": {
            "development": {"role": DEV_ROLE, "note": "samples used to train / select the frozen model"},
            EXT_COHORT: {"role": EXT_ROLE, "note": "never used for training or model selection; inference-only"},
        },
        "n_development_strains": int(len(internal_strains)),
        "n_external_PRJEB2138_strains": int(len(external_strains)),
        "n_external_PRJEB2138_R": int(n_r_ext),
        "n_external_PRJEB2138_S": int(n_s_ext),
        "n_external_PRJEB2138_other": int(n_i_ext),
        "n_joint_strains": int(len(joint_strains)),
        "id_overlap": int(len(internal_ids & external_ids)),
        "external_labels": str(EXT_LABEL_CSV),
        "external_samples_dir": str(DATA_DIR),
        "joint_analysis_data": str(joint_path),
        "joint_split_records": str(split_path),
        "note": (
            "PRJEB2138 is an independent external test set for performance; "
            "the frozen final model's interpretability is computed jointly over development + external samples."
        ),
    }
    manifest_path = out_dir / "joint_analysis_manifest.json"
    with open(manifest_path, "w", encoding="utf-8") as f:
        json.dump(manifest, f, ensure_ascii=False, indent=2)

    print(
        f"[{drug}] DONE: dev={len(internal_strains)} ext={len(external_strains)} "
        f"(R={n_r_ext}, S={n_s_ext}, other={n_i_ext}) joint={len(joint_strains)}",
        flush=True,
    )
    return manifest


def main() -> None:
    parser = argparse.ArgumentParser(description="Build joint development + PRJEB2138 analysis payload for the final α=0 model.")
    parser.add_argument("--drug", type=str, default="all", help="single drug or all")
    parser.add_argument("--max_strains", type=int, default=0, help="cap external strains per drug (smoke test)")
    args = parser.parse_args()

    drugs = DRUGS if str(args.drug).strip().lower() == "all" else [str(args.drug).strip().upper()]
    if not EXT_LABEL_CSV.is_file():
        raise FileNotFoundError(f"external label file missing: {EXT_LABEL_CSV}")
    if not (PROCESSED_ROOT / "feature_vocabs.json").is_file():
        raise FileNotFoundError(f"processed feature vocabs missing under: {PROCESSED_ROOT}")

    manifests = []
    for drug in drugs:
        manifests.append(build_one(drug, max_strains=int(args.max_strains)))
    summary_path = EXP / "joint_analysis_data" / "joint_build_summary.json"
    summary_path.parent.mkdir(parents=True, exist_ok=True)
    with open(summary_path, "w", encoding="utf-8") as f:
        json.dump({"drugs": manifests, "total": len(manifests)}, f, ensure_ascii=False, indent=2)
    print(f"[done] joint build summary -> {summary_path}")


if __name__ == "__main__":
    main()

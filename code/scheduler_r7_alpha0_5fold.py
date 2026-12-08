#!/usr/bin/env python3
"""Resident scheduler: α=0 five-fold CV for the r7 no-WHO-weight experiment.

Rebuilds the development-cohort model-selection panels (Figure 3B/C/D, Figure 4
MIC context, Supplementary Tables S1/S2) under the final recipe so the whole
manuscript is uniformly produced from the same final model.

Recipe is byte-for-byte the comparing_3_exps_260712 5-fold recipe except for the
input AF filtering applied to the afge75 variant. Reuses the same shared fold
splits as comparing_3 so folds are identical. comparing_3 is a historical record
only and must not feed live manuscript figures.

Slot model (mirrors scheduler_r7_alpha0_extra8.py): one fold per GPU, completion
detected by "Model weights saved to" in the fold log (NO ps → no DataLoader-worker
overcount, robust to the classifier). Waits for the extra8 fulltrain to finish
(all 8 EXTRA8 fulltrain logs done) before claiming GPUs. 18 drugs × 2 variants ×
5 folds = 180 runs. GPUs 0,1,2,3 (all authorized for TRAINING).
Detached children use start_new_session=True.
"""
import os, subprocess, sys, time, shutil
from pathlib import Path

ROOT = str(Path(__file__).resolve().parents[1])
EXP = f"{ROOT}/models"
SHARED = f"{ROOT}/data/splits"
LABEL = f"{ROOT}/data/final_result.csv"
ALL = ["AMK", "BDQ", "CFZ", "CPM", "DLM", "EMB", "ETO", "INH", "KAN", "LFX",
       "LZD", "MFX", "OFX", "PAS", "PTO", "PZA", "RIF", "SM"]
GPUS = [0, 1, 2, 3]

# extra8 fulltrain identity — used only to detect when GPUs free up.
EXTRA8 = ["BDQ", "CFZ", "DLM", "ETO", "KAN", "LZD", "PAS", "PTO"]
FT_SUFFIX = "_alpha0_noaux_mic010_fulltrain_fixed20ep"
# All 18 drugs' interpretability analyze+mutcomb (phase 1+2) must finish before the
# 5-fold claims GPUs — those GPU jobs run on GPUs 0-2 and would otherwise contend.
ALL18 = ["AMK", "BDQ", "CFZ", "CPM", "DLM", "EMB", "ETO", "INH", "KAN", "LFX",
         "LZD", "MFX", "OFX", "PAS", "PTO", "PZA", "RIF", "SM"]

VARIANTS = {"fullaf": {"af_min": None}, "afge75": {"af_min": 0.75}}


def log(m):
    print(f"[{time.strftime('%m-%d %H:%M:%S')}] {m}", flush=True)


def ft_done(drug):
    lp = f"{EXP}/fullaf/logs_fulltrain/{drug}_final{FT_SUFFIX}.train.log"
    return os.path.exists(lp) and "Model weights saved to" in open(lp).read()


def mutcomb_done(drug):
    return os.path.exists(f"{EXP}/fullaf/analysis_mutcomb/{drug}/final_all/mutation_single.csv")


def wait_for_gpu_free():
    """Wait until (a) all 18 fulltrain models are trained, and (b) all 18 drugs'
    interpretability analyze+mutcomb (GPU-bound, GPUs 0-2) are done — i.e. no other
    GPU job is running — before this 5-fold claims all 4 GPUs."""
    while True:
        ft_left = [d for d in EXTRA8 if not ft_done(d)]
        mc_left = [d for d in ALL18 if not mutcomb_done(d)]
        if not ft_left and not mc_left:
            log("fulltrain + 18-drug interpretability GPU work complete — 30s margin")
            time.sleep(30)
            return
        log(f"waiting for GPUs: fulltrain_left={ft_left} mutcomb_left={mc_left}")
        time.sleep(60)


def phase_cv(variant):
    exp_root = f"{EXP}/{variant}_5fold"
    os.makedirs(f"{exp_root}/model_weights", exist_ok=True)
    os.makedirs(f"{exp_root}/logs_5fold", exist_ok=True)
    os.makedirs(f"{exp_root}/metrics", exist_ok=True)
    src_cfg = f"{EXP}/fullaf/model_config.json"
    dst_cfg = f"{exp_root}/model_config.json"
    if os.path.exists(src_cfg) and not os.path.exists(dst_cfg):
        shutil.copy(src_cfg, dst_cfg)
    suffix = f"_{variant}_alpha0_noaux_mic010"
    v = VARIANTS[variant]

    tasks = []
    for d in ALL:
        for fold in range(1, 6):
            sf = f"{SHARED}/{d}_final_fold{fold}of5.json"
            if os.path.exists(sf):
                tasks.append((d, fold, sf))
            else:
                log(f"MISSING split (skipped): {sf}")

    def lp(d, fold):
        return f"{exp_root}/logs_5fold/{d}_final{suffix}_fold{fold}of5.train.log"

    def is_done(d, fold):
        p = lp(d, fold)
        return os.path.exists(p) and "Model weights saved to" in open(p).read()

    def launch(d, fold, sf, gpu):
        sufx = f"{suffix}_fold{fold}of5"
        logpath = lp(d, fold)
        env = os.environ.copy()
        env["PYTHONPATH"] = os.pathsep.join([f"{ROOT}/code/tbmutformer", f"{ROOT}/code/analysis"])
        env["DR_DISABLE_TQDM"] = "1"
        cmd = [sys.executable, "-u", f"{ROOT}/code/tbmutformer/main.py", "--drug", d, "--dataset", "final",
               "--data_root", f"{ROOT}/data", "--label_file", LABEL,
               "--epochs", "20", "--fixed_epochs", "20", "--use_gpu", str(gpu),
               "--exp_root", exp_root, "--split_ids_file", sf,
               "--output_suffix", sufx,
               "--skip_internal_post_eval", "--disable_lineage_aux",
               "--disable_disruption_aux", "--mic_aux_weight", "0.1",
               ]
        if v["af_min"] is not None:
            cmd += ["--mutation_af_min", str(v["af_min"]),
                    "--mutation_af_filter_missing", "drop"]
        with open(logpath, "a") as f:
            subprocess.Popen(cmd, cwd=ROOT, stdout=f, stderr=subprocess.STDOUT,
                             stdin=subprocess.DEVNULL, start_new_session=True, env=env)
        log(f"GPU {gpu}: {variant}/{d} fold{fold}of5 (dispatched)")

    done = set((d, f) for d, f, _ in tasks if is_done(d, f))
    running = {}  # (d,fold) -> gpu
    pending = [(d, f, sf) for d, f, sf in tasks if (d, f) not in done]
    log(f"{variant}: {len(done)} pre-done, {len(pending)} pending, {len(tasks)} total")

    for gpu in GPUS:
        if pending:
            d, fold, sf = pending.pop(0)
            launch(d, fold, sf, gpu)
            running[(d, fold)] = gpu

    while len(done) < len(tasks):
        time.sleep(30)
        for key in list(running):
            d, fold = key
            if is_done(d, fold):
                gpu = running.pop(key)
                done.add(key)
                log(f"DONE {variant}/{d} fold{fold} (GPU {gpu}) -> {len(done)}/{len(tasks)}")
                if pending:
                    nd, nf, nsf = pending.pop(0)
                    launch(nd, nf, nsf, gpu)
                    running[(nd, nf)] = gpu
        if int(time.time()) % 300 < 30:
            log(f"{variant} status: {len(done)} done, {len(running)} running, {len(pending)} pending")
    log(f"{variant}_5fold COMPLETE: {len(done)}/{len(tasks)}")


if __name__ == "__main__":
    log("=== r7 5-fold scheduler start ===")
    wait_for_gpu_free()
    log("=== PHASE A: fullaf 5-fold ===")
    phase_cv("fullaf")
    log("=== PHASE B: afge75 5-fold ===")
    phase_cv("afge75")
    log("=== ALL 5-fold PHASES COMPLETE ===")

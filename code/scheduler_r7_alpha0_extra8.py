#!/usr/bin/env python3
"""
R7 — extend the codon-fixed final model to the FULL 18-drug scope for
the interpretability figures (Fig 9 bubble / Fig 10 combination), which run off
the 18-drug development model.

The 10 headline drugs are already trained in
experiments/r7_noWHOweight_alpha0_0712/fullaf. This scheduler trains ONLY the 8
remaining drugs into the SAME directory, with the identical 260712 codon-fixed
recipe (mic 0.1, fulltrain fixed 20ep,
codon-fixed rebuilt splits). These 8 have no PRJEB2138 external phenotype, so
NO external eval is run — training only.

Rationale: 260706 / 260710 are PRE-codon-fix and must NOT be reused. Only the
260712 recipe is valid; this reproduces it for the 8 extra drugs.
"""
import os, subprocess, sys, time
from pathlib import Path

ROOT  = str(Path(__file__).resolve().parents[1])
SPLITS = f"{ROOT}/data/splits"                                 # codon-fixed shared_split source
EXP   = f"{ROOT}/models"                                       # SAME dir as headline 10-drug alpha=0
LABEL = f"{ROOT}/data/final_result.csv"                        # development cohort labels (24906)
# The 8 development-only drugs NOT in the 10-drug external scope:
EXTRA8 = ["BDQ", "CFZ", "DLM", "ETO", "KAN", "LZD", "PAS", "PTO"]
GPUS = [0, 1, 2, 3]
SUFFIX = "_alpha0_noaux_mic010_fulltrain_fixed20ep"

def log(msg):
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)

def train_log_path(drug):
    return f"{EXP}/fullaf/logs_fulltrain/{drug}_final{SUFFIX}.train.log"

def is_done(drug):
    lp = train_log_path(drug)
    return os.path.exists(lp) and "Model weights saved to" in open(lp).read()

def split_file(drug):
    return f"{SPLITS}/{drug}_final_fulltrain_all.json"

def launch_train(drug, gpu):
    env = os.environ.copy()
    env["PYTHONPATH"] = os.pathsep.join([f"{ROOT}/code/tbmutformer", f"{ROOT}/code/analysis"])
    env["DR_DISABLE_TQDM"] = "1"
    lp = train_log_path(drug)
    os.makedirs(os.path.dirname(lp), exist_ok=True)
    sf = split_file(drug)
    if not os.path.exists(sf):
        raise RuntimeError(f"missing codon-fixed split for {drug}: {sf}")
    with open(lp, "a") as f:
        return subprocess.Popen([
            sys.executable, "-u", "code/tbmutformer/main.py",
            "--drug", drug, "--dataset", "final",
            "--data_root", f"{ROOT}/data", "--label_file", LABEL,
            "--epochs", "20", "--fixed_epochs", "20", "--use_gpu", str(gpu),
            "--exp_root", f"{EXP}/fullaf",
            "--split_ids_file", sf,
            "--output_suffix", SUFFIX,
            "--skip_internal_post_eval", "--disable_lineage_aux",
            "--disable_disruption_aux", "--mic_aux_weight", "0.1",
        ], cwd=ROOT, stdout=f, stderr=subprocess.STDOUT,
           stdin=subprocess.DEVNULL, start_new_session=True, env=env)

os.makedirs(f"{EXP}/fullaf/logs_fulltrain", exist_ok=True)

done = set(d for d in EXTRA8 if is_done(d))
running = {d: None for d in EXTRA8 if not is_done(d) and os.path.exists(train_log_path(d))}
pending = [d for d in EXTRA8 if d not in done and d not in running]
log(f"Start: done={sorted(done)} running={sorted(running)} pending={pending}")

gpu_busy = len(running)
for i in range(min(len(GPUS) - gpu_busy, len(pending))):
    d = pending.pop(0)
    gpu = GPUS[i + gpu_busy]
    launch_train(d, gpu); running[d] = gpu
    log(f"GPU {gpu}: {d} (dispatched)")

while len(done) < len(EXTRA8):
    time.sleep(30)
    for d in list(running):
        if is_done(d):
            gpu = running[d]; done.add(d); del running[d]
            log(f"DONE: {d} (GPU {gpu}) -> {len(done)}/{len(EXTRA8)}")
            if pending:
                nd = pending.pop(0)
                launch_train(nd, gpu); running[nd] = gpu
                log(f"GPU {gpu}: {nd} (dispatched)")
    if int(time.time()) % 300 < 30:
        log(f"Status: {len(done)} done, {len(running)} running, {len(pending)} pending")

log("ALL 8 EXTRA DRUGS DONE!")

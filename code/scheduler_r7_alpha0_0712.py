#!/usr/bin/env python3
"""
R7 scheduler — 0712 baseline version.

Mirrors the headline comparing_3_exps_260712 fullaf experiment exactly
(post-codon-fix, external test cohort = PRJEB2138, 10 drugs) and reuses its
shared splits and label files.

Scope: the 10 drugs 260712 trained + externally evaluated on PRJEB2138.
Runs on 4 GPUs (0,1,2,3) per user instruction.
Polls log files every 30s. No PID tracking. No cron dependency.
"""
import os, subprocess, time, glob
from pathlib import Path

ROOT  = str(Path(__file__).resolve().parents[1])
SPLIT_DIR = f"{ROOT}/data/splits"                              # headline baseline (reuse split)
EXP   = f"{ROOT}/models"
LABEL = f"{ROOT}/data/final_result.csv"                        # PRJEB2138 excluded in-place (24907 rows)
EXT_LABEL = f"{ROOT}/data/final_result_external_PRJEB2138.csv" # PRJEB2138 external cohort (841 samples)
DATA_DIR  = f"{ROOT}/data/final_processed_input_rebuilt/samples"
# 260712 trained + externally evaluated exactly these 10 drugs:
ALL = ["AMK","CPM","EMB","INH","LFX","MFX","OFX","PZA","RIF","SM"]
EXT = ["AMK","CPM","EMB","INH","LFX","MFX","OFX","PZA","RIF","SM"]
GPUS = [0, 1, 2, 3]
SUFFIX = "_alpha0_noaux_mic010_fulltrain_fixed20ep"

def log(msg):
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)

def train_log_path(drug):
    return f"{EXP}/fullaf/logs_fulltrain/{drug}_final{SUFFIX}.train.log"

def is_done(drug):
    lp = train_log_path(drug)
    return os.path.exists(lp) and "Model weights saved to" in open(lp).read()

def ext_done(drug):
    return os.path.exists(f"{EXP}/external_eval_PRJEB2138/fullaf/{drug}/{drug}.csv")

def launch_train(drug, gpu):
    env = os.environ.copy()
    env["PYTHONPATH"] = os.pathsep.join([f"{ROOT}/code/tbmutformer", f"{ROOT}/code/analysis"])
    env["DR_DISABLE_TQDM"] = "1"
    lp = train_log_path(drug)
    os.makedirs(os.path.dirname(lp), exist_ok=True)
    with open(lp, "a") as f:
        return subprocess.Popen([
            "python", "-u", f"{ROOT}/code/tbmutformer/main.py",
            "--drug", drug, "--dataset", "final",
            "--data_root", f"{ROOT}/data", "--label_file", LABEL,
            "--epochs", "20", "--fixed_epochs", "20", "--use_gpu", str(gpu),
            "--exp_root", f"{EXP}/fullaf",
            "--split_ids_file", f"{SPLIT_DIR}/{drug}_final_fulltrain_all.json",
            "--output_suffix", SUFFIX,
            "--skip_internal_post_eval", "--disable_lineage_aux",
            "--disable_disruption_aux", "--mic_aux_weight", "0.1",
        ], cwd=ROOT, stdout=f, stderr=subprocess.STDOUT,
           stdin=subprocess.DEVNULL, start_new_session=True, env=env)

def launch_ext(drug):
    ckpts = sorted(glob.glob(f"{EXP}/fullaf/model_weights/{drug}_final_*.pth"), reverse=True)
    if not ckpts:
        log(f"  WARN: no checkpoint for {drug}")
        return None
    env = os.environ.copy()
    env["PYTHONPATH"] = os.pathsep.join([f"{ROOT}/code/tbmutformer", f"{ROOT}/code/analysis"])
    elp = f"{EXP}/queue_logs/external_eval_alpha0_{drug}.log"
    os.makedirs(os.path.dirname(elp), exist_ok=True)
    with open(elp, "a") as f:
        return subprocess.Popen([
            "python", "-u", f"{ROOT}/code/tbmutformer/predict.py",
            "--experiment_dir", f"{EXP}/fullaf", "--data_root", f"{ROOT}/data",
            "--drug", drug, "--dataset", "final", "--eval_split", "all",
            "--model_path", ckpts[0],
            "--label_files", EXT_LABEL, "--data_dirs", DATA_DIR,
            "--output_dir", f"{EXP}/external_eval_PRJEB2138/fullaf/{drug}",
            "--use_gpu", "0",
        ], cwd=ROOT, stdout=f, stderr=subprocess.STDOUT,
           stdin=subprocess.DEVNULL, start_new_session=True, env=env)

os.makedirs(f"{EXP}/fullaf/logs_fulltrain", exist_ok=True)
os.makedirs(f"{EXP}/queue_logs", exist_ok=True)

# Initialize: find already-done and skip them (idempotent restart)
done = set(d for d in ALL if is_done(d))
ext_ok = set(d for d in EXT if ext_done(d))
running = {d: None for d in ALL if not is_done(d) and os.path.exists(train_log_path(d))}
pending = [d for d in ALL if d not in done and d not in running]

for d in EXT:
    if d in done and d not in ext_ok:
        launch_ext(d); ext_ok.add(d); log(f"Launched external: {d}")

log(f"Start: done={sorted(done)} running={sorted(running)} pending={pending}")

gpu_busy = len(running)
for i in range(min(len(GPUS) - gpu_busy, len(pending))):
    d = pending.pop(0)
    gpu = GPUS[i + gpu_busy]
    launch_train(d, gpu); running[d] = gpu
    log(f"GPU {gpu}: {d} (dispatched)")

while len(done) < len(ALL):
    time.sleep(30)
    for d in list(running):
        if is_done(d):
            gpu = running[d]; done.add(d); del running[d]
            log(f"DONE: {d} (GPU {gpu}) -> {len(done)}/{len(ALL)}")
            if d in EXT and d not in ext_ok:
                launch_ext(d); ext_ok.add(d); log(f"  External: {d}")
            if pending:
                nd = pending.pop(0)
                launch_train(nd, gpu); running[nd] = gpu
                log(f"GPU {gpu}: {nd} (dispatched)")
    for d in EXT:
        if d in done and d not in ext_ok and ext_done(d):
            ext_ok.add(d)
    if int(time.time()) % 300 < 30:
        log(f"Status: {len(done)} done, {len(running)} running, {len(pending)} pending, {len(ext_ok)} ext-ok")

log("ALL DONE!")
for d in sorted(EXT):
    f = f"{EXP}/external_eval_PRJEB2138/fullaf/{d}/{d}.csv"
    if os.path.exists(f):
        import csv
        r = list(csv.DictReader(open(f)))
        if r:
            try: log(f"  {d}: AUROC={float(r[-1].get('auroc','nan')):.4f}")
            except Exception: pass

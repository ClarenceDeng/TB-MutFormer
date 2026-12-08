#!/usr/bin/env python3
"""Train the AF>=75% fulltrain models and run PRJEB2138 external eval.

Needed for the external fullAF-vs-afge75 comparison table (TableS14): the external
low-AF benefit must be shown with the final recipe, not a discarded earlier run.

Recipe mirrors scheduler_r7_alpha0_0712.py (10-drug fulltrain, external PRJEB2138)
with the afge75 input filter added:
  --mutation_af_min 0.75 --mutation_af_filter_missing drop
Outputs under models/afge75_fulltrain/ and
models/external_eval_PRJEB2138/afge75/.
"""
import os, subprocess, sys, time, glob
from pathlib import Path

ROOT = str(Path(__file__).resolve().parents[1])
EXP = f"{ROOT}/models"
SPLITS = f"{ROOT}/data/splits"   # fulltrain split JSONs
OUT  = f"{EXP}/afge75_fulltrain"
EXT_OUT = f"{EXP}/external_eval_PRJEB2138/afge75"
LABEL = f"{ROOT}/data/final_result.csv"
EXT_LABEL = f"{ROOT}/data/final_result_external_PRJEB2138.csv"
DATA_DIR = f"{ROOT}/data/final_processed_input_rebuilt/samples"
DRUGS = ["AMK", "CPM", "EMB", "INH", "LFX", "MFX", "OFX", "PZA", "RIF", "SM"]
GPUS = [0, 1, 2]
LOGDIR = f"{EXP}/logs_afge75_fulltrain"
PY = sys.executable
SUFFIX = "_afge75_alpha0_noaux_mic010_fulltrain_fixed20ep"
os.makedirs(LOGDIR, exist_ok=True)


def log(m):
    print(f"[{time.strftime('%H:%M:%S')}] {m}", flush=True)


def model_path(drug):
    g = sorted(glob.glob(f"{OUT}/model_weights/{drug}_final_*{SUFFIX}*.pth"))
    return g[0] if g else None


def done(drug):
    lp = f"{OUT}/logs_fulltrain/{drug}_final{SUFFIX}.train.log"
    return os.path.exists(lp) and "Model weights saved to" in open(lp).read()


def ext_done(drug):
    return os.path.exists(f"{EXT_OUT}/{drug}/{drug}.csv")


def launch_train(drug, gpu):
    env = os.environ.copy(); env["PYTHONPATH"] = os.pathsep.join([f"{ROOT}/code/tbmutformer", f"{ROOT}/code/analysis"]); env["DR_DISABLE_TQDM"] = "1"
    lp = f"{OUT}/logs_fulltrain/{drug}_final{SUFFIX}.train.log"
    os.makedirs(os.path.dirname(lp), exist_ok=True)
    with open(lp, "a") as f:
        return subprocess.Popen([
            PY, "-u", f"{ROOT}/code/tbmutformer/main.py", "--drug", drug, "--dataset", "final",
            "--data_root", f"{ROOT}/data", "--label_file", LABEL,
            "--epochs", "20", "--fixed_epochs", "20", "--use_gpu", str(gpu),
            "--exp_root", OUT,
            "--split_ids_file", f"{SPLITS}/{drug}_final_fulltrain_all.json",
            "--output_suffix", SUFFIX, "--skip_internal_post_eval",
            "--disable_lineage_aux", "--disable_disruption_aux", "--mic_aux_weight", "0.1",
            "--mutation_af_min", "0.75", "--mutation_af_filter_missing", "drop",
        ], cwd=ROOT, stdout=f, stderr=subprocess.STDOUT, stdin=subprocess.DEVNULL,
           start_new_session=True, env=env)


def launch_ext(drug):
    ck = model_path(drug)
    if not ck:
        return None
    env = os.environ.copy(); env["PYTHONPATH"] = os.pathsep.join([f"{ROOT}/code/tbmutformer", f"{ROOT}/code/analysis"])
    elp = f"{EXP}/queue_logs/external_eval_afge75_{drug}.log"
    os.makedirs(os.path.dirname(elp), exist_ok=True)
    with open(elp, "a") as f:
        return subprocess.Popen([
            PY, "-u", f"{ROOT}/code/tbmutformer/predict.py", "--experiment_dir", OUT,
            "--data_root", f"{ROOT}/data", "--drug", drug, "--dataset", "final",
            "--eval_split", "all", "--model_path", ck,
            "--label_files", EXT_LABEL, "--data_dirs", DATA_DIR,
            "--output_dir", f"{EXT_OUT}/{drug}", "--use_gpu", "0",
        ], cwd=ROOT, stdout=f, stderr=subprocess.STDOUT, stdin=subprocess.DEVNULL,
           start_new_session=True, env=env)


done_set = set(d for d in DRUGS if done(d))
ext_ok = set(d for d in DRUGS if ext_done(d))
pending = [d for d in DRUGS if d not in done_set]
running = {}
free = list(GPUS)
log(f"Start: done={sorted(done_set)} pending={pending}")
for d in DRUGS:
    if d in done_set and d not in ext_ok:
        launch_ext(d); ext_ok.add(d); log(f"ext: {d}")

while free and pending:
    d = pending.pop(0); g = free.pop(0)
    running[d] = (launch_train(d, g), g); log(f"GPU {g}: train {d}")

while running:
    time.sleep(30)
    for d in list(running):
        proc, g = running[d]
        if proc.poll() is None:
            continue
        del running[d]
        if done(d):
            done_set.add(d)
            log(f"DONE train: {d} ({len(done_set)}/10)")
            if d not in ext_ok:
                launch_ext(d); ext_ok.add(d); log(f"ext: {d}")
        else:
            log(f"FAIL train: {d} rc={proc.poll()}")
        free.append(g)
        if pending:
            nd = pending.pop(0); ng = free.pop(0)
            running[nd] = (launch_train(nd, ng), ng); log(f"GPU {ng}: train {nd}")

# wait for any external evals still running
for d in DRUGS:
    while not ext_done(d):
        log(f"waiting ext {d}"); time.sleep(30)
log("ALL DONE: afge75 fulltrain + external eval")

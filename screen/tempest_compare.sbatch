#!/bin/bash
# TempestExtremes against IPART (user, 2026-11-24): tempest_compare.py, one chosen case per array task
# (task i = case i of output/jcm_screen/cases.json); needs select_screen.py's records.pkl and screen.json.
#
#   cd /projects/$USER/SAFARI-AR-experiments && sbatch --export=NONE --array=0-49 screen/tempest_compare.sbatch
#
# Needs the `tempest` env (SAFARI-AR-tools scripts/setup_tempest_env.sbatch).
# Resources: DetectBlobs and one IPART run on the case's screen, as select_screen.sbatch (acpu, 4 CPUs at MaxMemPerCPU 3840 MB =
# 15.36 GB, 1 h; those tasks took ~10 min).
#SBATCH --job-name=ar-tempest
#SBATCH --account=ucb-general
#SBATCH --partition=acpu
#SBATCH --qos=cpu-normal
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=15360M
#SBATCH --time=01:00:00
#SBATCH --output=logs/%x.%A_%a.out
set -euo pipefail
cd /projects/$USER/SAFARI-AR-experiments/screen
PY=/projects/$USER/software/anaconda/envs/safari-ar/bin/python
CASE=$($PY -c "import json, sys; print(json.load(open('../output/jcm_screen/cases.json'))['cases'][int(sys.argv[1])]['id'])" "${SLURM_ARRAY_TASK_ID:?array job}")
if [[ "${SLURM_ARRAY_TASK_ID}" == "${SLURM_ARRAY_TASK_MIN}" ]]; then
    $PY -W ignore::FutureWarning -m pytest -q -p no:cacheprovider test_diagnose_detection.py
fi
$PY -W ignore::FutureWarning tempest_compare.py "$CASE"

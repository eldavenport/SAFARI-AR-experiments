#!/bin/bash
# Stage 3 screen: screen_forecast.py, one ERA5 candidate per array task (task i = case i of
# ../output/era5_candidates/ar_cases.json), into ../output/jcm_screen/<case>/screen_ivt.npz.
#
#   cd /projects/$USER/SAFARI-AR-experiments/jcm && sbatch --export=NONE --array=<i,j,...>%4 screen.sbatch
#
# GPU: the full RTX PRO 6000, the GPU type of the stage-4 adjoint runs, so those repeat this trajectory (the H200 2g
# slice repeats the RTX's, the 3g slice does not beyond 1 day: COMPUTE_REFERENCE.md section 2). gpu-normal caps a user
# at 4 RTX GPUs (%4). Forward only: ~15 GiB GPU and ~23 GiB host (fpv_perturb.sbatch), so 64G = 6 CPUs at
# MaxMemPerCPU 11500. Time: 240 steps at 1.29 s (SAFARI-DA LESSONS 2026-11-19, new stack) ~ 5.2 min plus ~1-2 min
# set-up and compile: 30 min.
#SBATCH --job-name=ar-screen
#SBATCH --account=ucb-general
#SBATCH --partition=artxpro6000
#SBATCH --qos=gpu-normal
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gres=gpu:rtx_pro_6000:1
#SBATCH --cpus-per-task=6
#SBATCH --mem=64G
#SBATCH --time=00:30:00
#SBATCH --output=logs/%x.%A_%a.out
set -eo pipefail   # no -u: the conda/module shell functions reference unset variables
cd /projects/$USER/SAFARI-AR-experiments/jcm
module purge
module load miniforge
conda activate jcm-jem-veros
unset LD_LIBRARY_PATH   # CUDA/cuDNN come from the jax[cuda12] wheels (run_ar_peak.sbatch)
bash ./check_upstream.sh
export T255_AR_SUITE=../output/era5_candidates SCREEN_DIR=jcm_screen
# first argument east: the eastern suite's candidates (era5_candidates/select_east.py), into ../output/jcm_screen_east
if [[ "${1:-}" == east ]]; then export T255_AR_SUITE=../output/era5_east SCREEN_DIR=jcm_screen_east; fi
T255_CASE=$(python -c "import json, sys; print(json.load(open(sys.argv[2] + '/ar_cases.json'))['cases'][int(sys.argv[1])]['id'])" "${SLURM_ARRAY_TASK_ID:?array job}" "$T255_AR_SUITE")
export T255_CASE T255_OUTPUT=../output/${SCREEN_DIR}/${T255_CASE}
source ./data_paths.sh
export HF_HUB_OFFLINE=1 PYTHONUNBUFFERED=1
echo "case $T255_CASE  host $(hostname)  job ${SLURM_JOB_ID}  start $(date -Is)"
nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv
test -f "$T255_ERA5_INITIAL_FILE" && test -f "$T255_ERA5_SST_FILE" && test -f "$T255_GLORYS_FILE" || { echo "prefetch missing: run prefetch_screen.sbatch"; exit 1; }
python screen_forecast.py
echo "end $(date -Is)"

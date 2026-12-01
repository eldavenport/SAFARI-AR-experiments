#!/bin/bash
# Diagnostic of the forecast-clock |IVT| oscillation (user, 2026-11-30): oscillation_probe.py, the screen forecast with
# hourly global IVT, column vapour, surface pressure and precipitation (1.4 GB per case). Task i = case i of
# ../output/era5_candidates/ar_cases.json), into ../output/oscillation_probe/<case>/hourly.npz.
#
#   cd /projects/$USER/SAFARI-AR-experiments/jcm && sbatch --export=NONE --array=<i,j> oscillation_probe.sbatch [passes] [psadj] [top]
#
# [passes] (default 0): number of mode_initialization.remove_mode passes before the forecast (38 coupled steps each,
# ~1 min); the output then goes to ../output/oscillation_probe_init<passes>/<case>.
#
# [psadj] (default 0): 1 sets T255_PS_ADJUST=1 (hydrostatic_adjustment.py, Test A); the output then goes to
# ../output/oscillation_probe_psadj/<case>.
#
# [top] (default 0): 1 sets T255_TOP_ERA5 to the case's file from top_level_era5.py (fetched beforehand); the output
# then goes to ../output/oscillation_probe_top/<case>.
#
# GPU: the full RTX PRO 6000, the GPU type of the stage-4 adjoint runs, so those repeat this trajectory (the H200 2g
# slice repeats the RTX's, the 3g slice does not beyond 1 day: COMPUTE_REFERENCE.md section 2). gpu-normal caps a user
# at 4 RTX GPUs (%4). Forward only: ~15 GiB GPU and ~23 GiB host (fpv_perturb.sbatch), so 64G = 6 CPUs at
# MaxMemPerCPU 11500. Time: 240 steps at 1.29 s (SAFARI-DA LESSONS 2026-11-19, new stack) ~ 5.2 min plus ~1-2 min
# set-up and compile: 30 min.
#SBATCH --job-name=ar-osc-probe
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
export T255_AR_SUITE=../output/era5_candidates
T255_CASE=$(python -c "import json, sys; print(json.load(open(sys.argv[2] + '/ar_cases.json'))['cases'][int(sys.argv[1])]['id'])" "${SLURM_ARRAY_TASK_ID:?array job}" "$T255_AR_SUITE")
export T255_MODE_INIT=${1:-0}
SUFFIX=""; [[ "$T255_MODE_INIT" != 0 ]] && SUFFIX="_init${T255_MODE_INIT}"
export T255_PS_ADJUST=${2:-0}
[[ "$T255_PS_ADJUST" != 0 ]] && SUFFIX="${SUFFIX}_psadj"
[[ "${3:-0}" != 0 ]] && SUFFIX="${SUFFIX}_top"
export T255_CASE T255_OUTPUT=../output/oscillation_probe${SUFFIX}/${T255_CASE}
source ./data_paths.sh
export HF_HUB_OFFLINE=1 PYTHONUNBUFFERED=1
if [[ "${3:-0}" != 0 ]]; then
  export T255_TOP_ERA5=$DATA_ROOT/era5_top_$(python -c "import t255_common as c; print(c.START)").nc
  test -f "$T255_TOP_ERA5" || { echo "missing $T255_TOP_ERA5: run top_level_era5.py"; exit 1; }
fi
echo "case $T255_CASE  host $(hostname)  job ${SLURM_JOB_ID}  start $(date -Is)"
nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv
test -f "$T255_ERA5_SST_FILE" && test -f "$T255_GLORYS_FILE" || { echo "prefetch missing: run prefetch_screen.sbatch"; exit 1; }
python oscillation_probe.py
echo "end $(date -Is)"

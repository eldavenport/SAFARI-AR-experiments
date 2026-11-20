#!/bin/bash
# GLORYS initial ocean states of the SPEEDY vs ECHAM forecast comparison (forecast_compare.py; user, 2026-11-10):
# task i = FPV case i (fpv_common.CASES, 22 cases), started 120 h before its ERA5 peak (t255_common lead120), GLORYS
# at 00 UTC of that date. Only the GLORYS steps of prefetch_02_t255_data.py, plus that date's ERA5 SST (the GLORYS
# step's offline mismatch check reads it; job 35564510 failed without it): the ERA5 initial states and ECHAM's
# forcing are read by the GPU job itself (as echam_benchmark.sbatch), and verification uses WB2 (forecast_verify.py).
# Resources as prefetch_02_t255.sbatch (32G: two 1/12-degree daily means per variable); earlier full prefetches took
# 4.5-7 min per case (jobs 34972946, 35007614), so 1 h.
#
#   sbatch --array=0-21%6 forecast_compare_prefetch.sbatch
#   sbatch --export=NONE --array=0-21%6 forecast_compare_prefetch.sbatch lead144   # 144 h before the peak (lead144)
#SBATCH --job-name=fc-prefetch
#SBATCH --account=ucb-general
#SBATCH --partition=acpu
#SBATCH --qos=cpu-normal
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=01:00:00
#SBATCH --mail-type=FAIL
#SBATCH --mail-user=ellen.davenport@colorado.edu
#SBATCH --output=logs/%x.%A_%a.out

set -eo pipefail   # no -u: the conda/module shell functions reference unset variables
cd "${SLURM_SUBMIT_DIR}"
module purge
module load miniforge
conda activate jcm-jem-veros
unset LD_LIBRARY_PATH

export T255_AR_SUITE=output/ar_cases_peak
if [[ "${1:-}" == lead144 ]]; then export T255_AR_SUITE=output/ar_cases_peak_lead144; fi
# The case first: t255_common (imported by fpv_common) refuses lead120 without a case.
T255_CASE=$(python -c "import sys, fpv_common; print(fpv_common.CASES[int(sys.argv[1])])" "${SLURM_ARRAY_TASK_ID:?array job}")
export T255_CASE T255_EXPERIMENT=${1:-lead120}
source ./data_paths.sh
if [[ -f ~/.copernicusmarine_env ]]; then source ~/.copernicusmarine_env; fi
export JAX_PLATFORMS=cpu PYTHONUNBUFFERED=1
echo "case $T255_CASE  start $(python -c 'import t255_common as c; print(c.START)')  GLORYS $T255_GLORYS_FILE  $(date -Is)"
python prefetch_02_t255_data.py --only era5_sst glorys_initial_state glorys_veros_check
python prefetch_02_t255_data.py --check --only era5_sst glorys_initial_state glorys_veros_check
echo "end $(date -Is)"

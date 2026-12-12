#!/bin/bash
# Stage 3 inputs: the ERA5 initial atmosphere (era5_initial.py, 37 levels), ERA5 SST and the GLORYS initial ocean state at 00 UTC of each ERA5 candidate's start date
# (prefetch_02_t255_data.py, the steps SAFARI-DA's forecast_compare_prefetch.sbatch runs for lead144). Task i = case i of
# ../output/era5_candidates/ar_cases.json.
#
#   cd /projects/$USER/SAFARI-AR-experiments/jcm && sbatch --export=NONE --array=<i,j,...>%6 prefetch_screen.sbatch [steps]
#
# [steps] (default all four): e.g. era5_initial alone when the SST and GLORYS files exist (2-3 min, < 15 GB).
#
# Resources as SAFARI-DA's forecast_compare_prefetch.sbatch: 32G (two 1/12-degree daily means per variable), 4 CPUs; its lead144
# tasks took 2-8 min (job 35797293), so 1 h.
#SBATCH --job-name=ar-screen-prefetch
#SBATCH --account=ucb-general
#SBATCH --partition=acpu
#SBATCH --qos=cpu-normal
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=01:00:00
#SBATCH --output=logs/%x.%A_%a.out
set -eo pipefail   # no -u: the conda/module shell functions reference unset variables
cd /projects/$USER/SAFARI-AR-experiments/jcm
module purge
module load miniforge
conda activate jcm-jem-veros
unset LD_LIBRARY_PATH
export T255_AR_SUITE=../output/era5_candidates
# first argument lead144: task i = case i of output/ar_cases_peak_lead144/ar_cases.json, at its lead144 start
# first argument east: the eastern suite's candidates (era5_candidates/select_east.py)
if [[ "${1:-}" == east ]]; then shift; export T255_AR_SUITE=../output/era5_east; fi
if [[ "${1:-}" == lead144 ]]; then shift; export T255_EXPERIMENT=lead144 T255_AR_SUITE=output/ar_cases_peak_lead144; fi
T255_CASE=$(python -c "import json, sys; print(json.load(open(sys.argv[2] + '/ar_cases.json'))['cases'][int(sys.argv[1])]['id'])" "${SLURM_ARRAY_TASK_ID:?array job}" "$T255_AR_SUITE")
export T255_CASE
source ./data_paths.sh
export JAX_PLATFORMS=cpu PYTHONUNBUFFERED=1
echo "case $T255_CASE  start $(python -c 'import t255_common as c; print(c.START)')  GLORYS $T255_GLORYS_FILE  $(date -Is)"
STEPS=${*:-era5_initial era5_sst glorys_initial_state glorys_veros_check}
python prefetch_02_t255_data.py --only $STEPS
python prefetch_02_t255_data.py --check --only $STEPS
echo "end $(date -Is)"

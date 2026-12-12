#!/bin/bash
# Stage 3: select_screen.py (IPART on one JCM screen, target AR, frozen core weights), one case per array task
# (task i = case i of output/era5_candidates/ar_cases.json); needs jcm/screen.sbatch's screen_ivt.npz.
#
#   cd /projects/$USER/SAFARI-AR-experiments && sbatch --export=NONE --array=<i,j,...> screen/select_screen.sbatch [east]
#
# east: the eastern suite (output/era5_east/ar_cases.json, output/jcm_screen_east; valid cost times east of 160 W).
#
# Resources: IPART memory grows with the field size: ~37 MB per 1-deg 6-h step (ERA5 sweep, LESSONS), T255 has 4.5x
# the cells, so ~165 MB x 40 steps ~ 7 GB; acpu, 4 CPUs at MaxMemPerCPU 3840 MB = 15.36 GB. The ERA5 check ran 1.5 s
# per 1-deg step (job 36041956), so ~5 min here plus the straightening of each record: 1 h.
#SBATCH --job-name=ar-screen-select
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
SUITE=era5_candidates; [[ "${1:-}" == east ]] && SUITE=era5_east
CASE=$($PY -c "import json, sys; print(json.load(open('../output/' + sys.argv[2] + '/ar_cases.json'))['cases'][int(sys.argv[1])]['id'])" "${SLURM_ARRAY_TASK_ID:?array job}" "$SUITE")
$PY -W ignore::FutureWarning select_screen.py "$CASE" ${1:-}

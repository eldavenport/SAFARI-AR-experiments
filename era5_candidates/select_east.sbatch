#!/bin/bash
# select_east.py: ERA5 ARs east of 160 W from the season sweeps (which must hold core_lat/core_lon) and the two S12
# figures. Reads one ERA5 time (two global 0.25-degree fields, ~17 MB) per panel from the ARCO store, 100 panels.
#
#   cd /projects/$USER/SAFARI-AR-experiments && sbatch --export=NONE era5_candidates/select_east.sbatch
#
# Resources: the 14 season pickles are ~120 MB on disk; 4 CPUs at acpu's MaxMemPerCPU 3840 MB = 15 GB; 1 h.
#SBATCH --job-name=ar-era5-east
#SBATCH --account=ucb-general
#SBATCH --partition=acpu
#SBATCH --qos=cpu-normal
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=15360M
#SBATCH --time=01:00:00
#SBATCH --output=logs/%x.%j.out
set -euo pipefail
cd /projects/$USER/SAFARI-AR-experiments/era5_candidates
export PYTHONUNBUFFERED=1 MPLBACKEND=Agg
/projects/$USER/software/anaconda/envs/safari-ar/bin/python -W ignore select_east.py "$@"   # --cases-only: the list without the figures

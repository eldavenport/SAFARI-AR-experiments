#!/bin/bash
# Stage 1a: IPART on ERA5, one October-March season per array task (sweep_season.py; 14 seasons, indices 0-13 of
# common.seasons(): 2010-01-07 .. 2023-01-06T18 peaks). Needs the safari-ar env (SAFARI-AR-tools/scripts/setup_env.sh).
#
#   cd /projects/$USER/SAFARI-AR-experiments && sbatch --export=NONE --array=13 era5_candidates/sweep.sbatch    # trial (done)
#   cd /projects/$USER/SAFARI-AR-experiments && sbatch --export=NONE --array=0-12 era5_candidates/sweep.sbatch  # rest
#
# Resources (measured, jobs 36045760/36045761): peak RSS grows with the loaded days, 12.6 GB for 89 days and 15.1 GB
# for 103 days; four 187-day seasons were OOM-killed at 15 GB. A full season (~187 days) is ~27 GB at 0.147 GB/day,
# so 10 CPUs at acpu's MaxMemPerCPU 3840 MB (scontrol show partition acpu) = 38.4 GB. Wall time 9-11 min for
# 89-103 days, so ~20 min per full season; 2 h requested.
#SBATCH --job-name=ar-era5-sweep
#SBATCH --account=ucb-general
#SBATCH --partition=acpu
#SBATCH --qos=cpu-normal
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=10
#SBATCH --mem=38400M
#SBATCH --time=02:00:00
#SBATCH --output=logs/%x.%A_%a.out
set -euo pipefail
cd /projects/$USER/SAFARI-AR-experiments/era5_candidates
/projects/$USER/software/anaconda/envs/safari-ar/bin/python -W ignore::FutureWarning sweep_season.py "$SLURM_ARRAY_TASK_ID"

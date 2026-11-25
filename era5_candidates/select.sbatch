#!/bin/bash
# Stage 1b: choose the ERA5 candidates from all season sweeps (select_candidates.py) -> output/era5_candidates/
# ar_cases.json. Run after every sweep task has finished, e.g. with --dependency=afterok:<sweep job id>.
#
#   cd /projects/$USER/SAFARI-AR-experiments && sbatch --export=NONE era5_candidates/select.sbatch
#
# Needs data/ibtracs (README there) for the cyclone rule.
# Resources: reads 14 season pickles (NH tracked records with axes and contours, tens of MB each) and two IBTrACS
# basin files (13 MB), Hausdorff checks among the chosen tracks. acompile (short, light: SAFARI-DA CLAUDE.md rule 6), 1 CPU at MaxMemPerCPU 3840 MB.
#SBATCH --job-name=ar-era5-select
#SBATCH --account=ucb-general
#SBATCH --partition=acompile
#SBATCH --qos=compile
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=1
#SBATCH --mem=3840M
#SBATCH --time=00:30:00
#SBATCH --output=logs/%x.%j.out
set -euo pipefail
cd /projects/$USER/SAFARI-AR-experiments/era5_candidates
/projects/$USER/software/anaconda/envs/safari-ar/bin/python select_candidates.py

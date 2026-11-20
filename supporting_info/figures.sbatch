#!/bin/bash
# Regenerate the supporting figures of the ERA5 candidate sampling (fig_era5_sampling.py: S1-S4;
# fig_landfall_and_jumps.py: S5-S6; README.md here). Run after
# era5_candidates/select.sbatch. Figure regeneration is a batch job (SAFARI-DA CLAUDE.md rule 6).
#
#   cd /projects/$USER/SAFARI-AR-experiments && sbatch --export=NONE supporting_info/figures.sbatch
#
# Resources: two small pickles (~1000 + 70 rows with axes/contours), four figures; cartopy fetches Natural Earth
# coastlines on first use. acompile, 1 CPU at MaxMemPerCPU 3840 MB.
#SBATCH --job-name=ar-si-figures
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
cd /projects/$USER/SAFARI-AR-experiments/supporting_info
/projects/$USER/software/anaconda/envs/safari-ar/bin/python fig_era5_sampling.py
/projects/$USER/software/anaconda/envs/safari-ar/bin/python fig_landfall_and_jumps.py

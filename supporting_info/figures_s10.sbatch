#!/bin/bash
# The level-set core of the cost ivt_ar_excess on the 50 screens (user, 2026-11-24/25): screen/level_set.py (table
# output/jcm_screen/level_set.csv) and its figure S10 (fig_level_set.py); README.md here.
#
#   cd /projects/$USER/SAFARI-AR-experiments && sbatch --export=NONE supporting_info/figures_s10.sbatch
#
# Resources: per case one weights.npz and one screen_ivt.npz (94 MB as float32) and five connected-component
# labellings of a 384 x 768 field; an exploratory version took ~1 min for the 50 cases on acompile. acompile (short,
# light: SAFARI-DA CLAUDE.md rule 6), 1 CPU at MaxMemPerCPU 3840 MB, 15 min.
#SBATCH --job-name=ar-si-s10
#SBATCH --account=ucb-general
#SBATCH --partition=acompile
#SBATCH --qos=compile
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=1
#SBATCH --mem=3840M
#SBATCH --time=00:15:00
#SBATCH --output=logs/%x.%j.out
set -euo pipefail
PY=/projects/$USER/software/anaconda/envs/safari-ar/bin/python
cd /projects/$USER/SAFARI-AR-experiments/screen
$PY -W ignore::FutureWarning -m pytest -q -p no:cacheprovider test_level_set.py
$PY -W ignore::FutureWarning level_set.py
cd ../supporting_info
$PY -W ignore::FutureWarning fig_level_set.py

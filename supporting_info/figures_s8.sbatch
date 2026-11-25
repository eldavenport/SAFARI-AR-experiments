#!/bin/bash
# Stage 4 check (user, 2026-11-23): screen/window_gaps.py (table of the target ARs' window gaps) and its figure S8
# (fig_window_gaps.py); README.md here.
#
#   cd /projects/$USER/SAFARI-AR-experiments && sbatch --export=NONE supporting_info/figures_s8.sbatch
#
# Resources: per gap case (26) one records.pkl and one screen_ivt.npz (94 MB as float32, read twice: table and figure),
# IPART's linking distance for a few objects; acpu (acompile drained, LESSONS 2026-11-21), 2 CPUs at MaxMemPerCPU
# 3840 MB = 7.68 GB; minutes of work, 30 min.
#SBATCH --job-name=ar-si-s8
#SBATCH --account=ucb-general
#SBATCH --partition=acpu
#SBATCH --qos=cpu-normal
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=2
#SBATCH --mem=7680M
#SBATCH --time=00:30:00
#SBATCH --output=logs/%x.%j.out
set -euo pipefail
PY=/projects/$USER/software/anaconda/envs/safari-ar/bin/python
cd /projects/$USER/SAFARI-AR-experiments/screen
$PY -W ignore::FutureWarning -m pytest -q -p no:cacheprovider test_window_gaps.py
$PY -W ignore::FutureWarning window_gaps.py
cd ../supporting_info
$PY -W ignore::FutureWarning fig_window_gaps.py

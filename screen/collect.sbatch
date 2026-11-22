#!/bin/bash
# Stage 3: collect_screen.py (choose the suite's cases from the 70 JCM screens) and supporting figure S7
# (supporting_info/fig_jcm_screen.py). Run after screen/select_screen.sbatch.
#
#   cd /projects/$USER/SAFARI-AR-experiments && sbatch --export=NONE screen/collect.sbatch
#
# Resources: 70 small JSON files and one figure; acompile (short, light: SAFARI-DA CLAUDE.md rule 6), 1 CPU at
# MaxMemPerCPU 3840 MB.
#SBATCH --job-name=ar-screen-collect
#SBATCH --account=ucb-general
#SBATCH --partition=acompile
#SBATCH --qos=compile
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=1
#SBATCH --mem=3840M
#SBATCH --time=00:20:00
#SBATCH --output=logs/%x.%j.out
set -euo pipefail
PY=/projects/$USER/software/anaconda/envs/safari-ar/bin/python
cd /projects/$USER/SAFARI-AR-experiments/screen && $PY collect_screen.py
cd ../supporting_info && $PY fig_jcm_screen.py

#!/bin/bash
# Figures and animations of review/REVIEW.md (make_figures.py).
#
#   cd /projects/$USER/SAFARI-AR-experiments && sbatch --export=NONE review/figures.sbatch [figure names]
#
# Resources: the 50 screens' screen_ivt.npz (94 MB each, one at a time), four results.npz (~1.5 GB each as float64
# daily fields are skipped by lazy loading), six global smoothings (~35 s each on one layer) and one ERA5 time per
# demonstration case from the ARCO store (two 0.25-degree fields); acpu, 9 CPUs at MaxMemPerCPU 3840 MB = 34.5 GB, 1 h.
#SBATCH --job-name=ar-review-figures
#SBATCH --account=ucb-general
#SBATCH --partition=acpu
#SBATCH --qos=cpu-normal
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=9
#SBATCH --mem=34560M
#SBATCH --time=01:00:00
#SBATCH --output=logs/%x.%j.out
set -euo pipefail
cd /projects/$USER/SAFARI-AR-experiments/review
PY=/projects/$USER/software/anaconda/envs/safari-ar/bin/python
# fpv_common (smooth, amplitudes) reads the suite from the environment, as jcm/fpv_perturb.sbatch ar_core sets it
export T255_EXPERIMENT=ar_core T255_AR_SUITE=../output/era5_candidates T255_CASE=npac_2013-01-14_18
# ffmpeg for the MP4s: the samudrace env's imageio_ffmpeg binary (SAFARI-DA plot_02_t255.py:526-529)
export FFMPEG=/projects/$USER/software/anaconda/envs/samudrace/lib/python3.11/site-packages/imageio_ffmpeg/binaries/ffmpeg-linux-x86_64-v7.0.2
export PYTHONPATH=/projects/$USER/SAFARI-AR-tools MPLBACKEND=Agg PYTHONUNBUFFERED=1
cd ../jcm    # t255_common resolves T255_AR_SUITE relative to jcm/
$PY -W ignore ../review/make_figures.py "$@"

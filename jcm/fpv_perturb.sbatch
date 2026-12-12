#!/bin/bash
# FPV stage B: fpv_perturb.py, one (case, lead, slab) per array task (fpv_common.task: 214 tasks,
# 0-29 the pilot, done in 35219886 and 35226735-7; 30-159 the expansion, 35230597; 160-213 LATE_CASES and
# SHORT_CASES, the latter at 1-5 days only). Needs stage A's
# output/fpv/<case>/A_gradient.npz and STATE_ROOT/<case>/carry_*.npz. Submit (from jcm_jem_veros/), splitting the
# array across GPU types to multiply the per-user caps (gpu-normal: h200_3g 4, h200_2g 6, a100_80gb 3, rtx full 4):
#
#   sbatch --array=30-159 fpv_perturb.sbatch                                                  # H200 3g.71gb (default)
#   sbatch --array=... -p ah200 --gres=gpu:h200_2g.35gb:1 fpv_perturb.sbatch
#   sbatch --array=... -p aa100 --gres=gpu:a100_80gb:1 --cpus-per-task=17 fpv_perturb.sbatch    # 3840 MB per CPU
#   sbatch --array=... -p artxpro6000 --gres=gpu:rtx_pro_6000:1 fpv_perturb.sbatch
# The lead144 suite (22 cases x leads 1, 3, 5 days x 2 slabs = 132 tasks; its stage A ran on the full RTX, whose
# trajectory the H200 2g slice repeats and the 3g slice does not beyond 1 day, COMPUTE_REFERENCE.md section 2):
#   sbatch --export=NONE --array=0-131 --gres=gpu:h200_2g.35gb:1 fpv_perturb.sbatch lead144
# The AR-core suite (50 cases x leads 1, 3, 5 days x 2 slabs = 300 tasks; stage A by run_ar_peak.sbatch ar_core, on
# the full RTX, so the same H200 2g slice); the longest task runs 10 x (5 days + 15 h) ~ 56 model days, ~23 min:
#   sbatch --export=NONE --array=<tasks> --gres=gpu:h200_2g.35gb:1 fpv_perturb.sbatch ar_core
#
# Resources (output/fpv/benchmark, FORWARD_VALIDATION.md hardware table): forward-only, 14.8 GiB GPU and ~23 GiB host
# on every type, so 64G (6 CPUs at MaxMemPerCPU=11500; 17 at 3840 on aa100). Time: the longest task (7-day lead)
# runs 10 x ~7.6 model days; at 13.9-24.2 s per day (H200 3g, A100 80GB, H200 2g) 18-31 min, at 30.3 s (RTX full)
# 38 min, plus ~2 min set-up and the host-side field interpolation: 1.5 h (pilot, 35226735-7: 8-46 min).
# Stage A ran on the full RTX; there the base J equals stage A's at every lead, on the H200 3g slice not beyond 1 day
# (LESSONS_LEARNED.md 2026-11-03): each result records J0_stage_A. Not for the RTX 1g slice (125 s per day).
#SBATCH --job-name=fpv-perturb
#SBATCH --account=ucb-general
#SBATCH --partition=ah200
#SBATCH --qos=gpu-normal
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gres=gpu:h200_3g.71gb:1
#SBATCH --cpus-per-task=6
#SBATCH --mem=64G
#SBATCH --time=01:30:00
#SBATCH --mail-type=FAIL
#SBATCH --mail-user=ellen.davenport@colorado.edu
#SBATCH --output=logs/%x.%A_%a.out

set -eo pipefail   # no -u: the conda/module shell functions reference unset variables
cd "${SLURM_SUBMIT_DIR}"

module purge
module load miniforge
conda activate jcm-jem-veros
unset LD_LIBRARY_PATH   # CUDA/cuDNN come from the jax[cuda12] wheels (run_02_t255.sbatch)
bash ./check_upstream.sh   # SAFARI-AR-experiments port: upstream pins

test -n "${SLURM_ARRAY_TASK_ID}" || { echo "submit as an array job: sbatch --array=30-159 $0"; exit 1; }
export T255_AR_SUITE=output/ar_cases_peak
# First argument lead144: the suite started 6 days before each ERA5 peak (t255_common "lead144"; user, 2026-11-16).
# Exported before the case lookup: fpv_common's leads, tasks and output directories follow the experiment.
if [[ "${1:-}" == lead144 ]]; then export T255_EXPERIMENT=lead144 T255_AR_SUITE=output/ar_cases_peak_lead144; fi
# lead144_l13: the 13-level initial state (run_ar_peak.sbatch lead144_l13), with the +/- 0.001 K noise pair
if [[ "${1:-}" == lead144_l13 ]]; then export T255_EXPERIMENT=lead144 T255_AR_SUITE=output/ar_cases_peak_lead144_l13 T255_INITIAL_LEVELS=13 T255_FPV_NOISE=1 PYTHONPATH=/projects/$USER/SAFARI-AR-tools; fi
# ar_core: the AR-centric suite (plan 2026-11-20, stage 4), cases = output/jcm_screen/cases.json (fpv_common.CASES)
# (PYTHONPATH: ar_core_cost.py imports ar_tools.cost, numpy and scipy only)
if [[ "${1:-}" == ar_core_ivt_peak ]]; then export T255_AR_COST=ivt_peak; fi   # SAFARI-DA's cost (ar_core_cost.py)
if [[ "${1:-}" == ar_core || "${1:-}" == ar_core_ivt_peak ]]; then export T255_EXPERIMENT=ar_core T255_AR_SUITE=../output/era5_candidates PYTHONPATH=/projects/$USER/SAFARI-AR-tools; fi
# ar_core_east: the eastern suite (user 2026-12-09), cases = output/jcm_screen_east/cases.json
if [[ "${1:-}" == ar_core_w24_east ]]; then export T255_AR_WINDOW_H=24; fi   # 24-h cost window (user 2026-12-10)
if [[ "${1:-}" == ar_core_east || "${1:-}" == ar_core_w24_east ]]; then export T255_EXPERIMENT=ar_core T255_AR_SCREEN=jcm_screen_east T255_AR_SUITE=../output/era5_east PYTHONPATH=/projects/$USER/SAFARI-AR-tools; fi
# Second and third arguments (ar_core only): the smoothed-pattern tests (user, 2026-12-06); the unsmoothed results stay.
#   <m>                  Gaussian of m x the base core's equivalent radius inside the North Pacific box: B_L<h>_<slab>_smooth<m>
#   <L>km <band>         Gaussian of L km over the whole ocean, pattern kept on global | tropics | extratropics
#                        (fpv_common.band_pattern): B_L<h>_<slab>_smooth<L>km_<band>
#   sbatch --export=NONE --array=<tasks> --gres=gpu:h200_2g.35gb:1 fpv_perturb.sbatch ar_core 1000km tropics
#   window               the window test (fpv_common.NOISE_AMPLITUDE_K; hourly |IVT| over peak +/- 12 h): B_L<h>_<slab>_window
#   sbatch --export=NONE --array=5,11,23,47 --gres=gpu:h200_2g.35gb:1 fpv_perturb.sbatch ar_core_east window
if [[ "${2:-}" == window ]]; then export T255_FPV_WINDOW=1; shift; fi
if [[ -n "${2:-}" ]]; then export T255_FPV_SMOOTH=$2; fi
if [[ -n "${3:-}" ]]; then export T255_FPV_BAND=$3; fi
T255_CASE=$(python -c "import sys, fpv_common; print(fpv_common.task(int(sys.argv[1]))[0])" "${SLURM_ARRAY_TASK_ID}")
export T255_CASE
source ./data_paths.sh
export HF_HUB_OFFLINE=1
export PYTHONUNBUFFERED=1

echo "host $(hostname)  job ${SLURM_JOB_ID}  start $(date -Is)  task ${SLURM_ARRAY_TASK_ID}: ${T255_CASE}"
nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv
python fpv_perturb.py --task "${SLURM_ARRAY_TASK_ID}"
echo "end $(date -Is)"

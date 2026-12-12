#!/bin/bash
# run_ar_peak.py on one RTX PRO 6000 (artxpro6000), one case of the peak-centred suite per array task:
#
#   sbatch --export=NONE --array=<i,j,...>%4 run_ar_peak.sbatch   # task i runs case i of
#                                  # output/ar_cases_peak/ar_cases.json into output/ar_cases_peak_surface/<case id>
#
# Surface-flux rerun (user, 2026-11-16): the 22 cases with a JCM peak (comparison/summary.csv, peak_found), i.e.
#   --array=0,2,5,6,7,11,12,14,19,20,21,23,24,27,28,29,30,31,32,36,37,39%4
# written to output/ar_cases_peak_surface so the suite's results stay; check_surface_rerun.py compares the two.
# Same GPU type as the suite (full RTX PRO 6000), on which a new job repeated J bit for bit and dJ/dT to 6e-8 of
# its maximum (LESSONS_LEARNED.md, 2026-11-02); the H200 is ~2x faster but does not (user, 2026-11-16: RTX).
#
# The lead144 suite (user, 2026-11-16; t255_common "lead144"): the same 22 indices with the argument lead144,
#   sbatch --export=NONE --time=01:15:00 --array=0,2,5,6,7,11,12,14,19,20,21,23,24,27,28,29,30,31,32,36,37,39%4 run_ar_peak.sbatch lead144
# into output/ar_cases_peak_lead144/<case id>, with stage A of the perturbation runs (output/fpv_lead144/<case id>,
# carries on scratch); needs SAFARI-DA's forecast_compare_prefetch.sbatch lead144 first. An 8-day forecast (~5 min), one sweep
# of <= 180 steps at 8.3 s (COMPUTE_REFERENCE.md section 0) ~ 25 min and the forecast again to peak + 12 h with
# three 2.33 GiB carry saves (~6 min): 1 h 15 min.
#
# The AR-core suite (plan 2026-11-20, stage 4; t255_common "ar_core"), on the screen's GPU type (full RTX PRO 6000):
#   sbatch --export=NONE --time=01:15:00 --array=<0-49>%4 run_ar_peak.sbatch ar_core
# into ../output/ar_core/<case id>, stage A into output/fpv_ar_core/<case id>; its inputs are prefetch_screen.sbatch's.
# A 10-day forecast (the screen's: ~6 min), one sweep to the cost's last step, peak + 15 h <= 183 steps (peaks <= 168 h,
# screen; ~26 min) and stage A (~6 min), as lead144: 1 h 15 min.
#
# (Timings from the earlier frozen-core cost, whose sweep ran to peak + 15 h; the excess cost ends at peak + 3 h.
# Case 0, npac_2013-01-14_06: job 36199696 took 34 min with stage A.)
#
# Requires prefetch_02_t255.sbatch for this suite: sbatch --array=0-14%4 prefetch_02_t255.sbatch output/ar_cases_peak
#
# Resource choices (as the removed fixed-box run_ar_cases.sbatch unless stated):
#  * GPU: one 96 GB RTX PRO 6000; the gradient peak is ~50 GB. Host memory 320G (measured peak 214 GB, job 34231079),
#    which needs 28 CPUs at MaxMemPerCPU=11500.
#  * Time: the 10-day forecast took 340-403 s and one 240-step sweep 27-34 min on this GPU (logs of the 6-degree
#    suite runs); two sweeps, no perturbed runs (user, 2026-10-28) and no plots: ~80 min with set-up, so 2 h.
#SBATCH --job-name=t255-ar-peak
#SBATCH --account=ucb-general
#SBATCH --partition=artxpro6000
#SBATCH --qos=gpu-normal
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gres=gpu:rtx_pro_6000:1
#SBATCH --cpus-per-task=28
#SBATCH --mem=320G
#SBATCH --time=02:00:00
#SBATCH --mail-type=END,FAIL
#SBATCH --mail-user=ellen.davenport@colorado.edu
#SBATCH --output=logs/%x.%A_%a.out

set -eo pipefail   # no -u: the conda/module shell functions reference unset variables
cd "${SLURM_SUBMIT_DIR}"

module purge
module load miniforge
conda activate jcm-jem-veros
unset LD_LIBRARY_PATH   # CUDA/cuDNN come from the jax[cuda12] wheels (run_02_t255.sbatch)

test -n "${SLURM_ARRAY_TASK_ID}" || { echo "submit as an array job: sbatch --export=NONE --array=<cases>%4 $0"; exit 1; }
# ar_core_ivt_peak: the same cases, trajectories and peaks with SAFARI-DA's cost (ar_core_cost.py: T255_AR_COST)
if [[ "${1:-}" == ar_core_ivt_peak ]]; then export T255_AR_COST=ivt_peak; fi
# ar_core_east: the eastern suite (user 2026-12-09): task i = case i of ../output/jcm_screen_east/cases.json
# ar_core_w24_east: the same with the cost's window at 24 h (user 2026-12-10; ar_core_cost.py: T255_AR_WINDOW_H)
if [[ "${1:-}" == ar_core_w24_east ]]; then export T255_AR_WINDOW_H=24; fi
if [[ "${1:-}" == ar_core_east || "${1:-}" == ar_core_w24_east ]]; then
    export T255_AR_SCREEN=jcm_screen_east
    T255_CASE=$(python -c "import json, sys; print(json.load(open('../output/jcm_screen_east/cases.json'))['cases'][int(sys.argv[1])]['id'])" "${SLURM_ARRAY_TASK_ID}")
    export T255_CASE T255_EXPERIMENT=ar_core T255_AR_SUITE=../output/era5_east T255_OUTPUT=../output/${1}/${T255_CASE}
elif [[ "${1:-}" == ar_core || "${1:-}" == ar_core_ivt_peak ]]; then   # AR-centric suite: task i = case i of ../output/jcm_screen/cases.json (50)
    T255_CASE=$(python -c "import json, sys; print(json.load(open('../output/jcm_screen/cases.json'))['cases'][int(sys.argv[1])]['id'])" "${SLURM_ARRAY_TASK_ID}")
    export T255_CASE T255_EXPERIMENT=ar_core T255_AR_SUITE=../output/era5_candidates T255_OUTPUT=../output/${1}/${T255_CASE}
    export PYTHONPATH=/projects/$USER/SAFARI-AR-tools   # ar_core_cost.py: ar_tools.cost (numpy and scipy only)
else
    export T255_AR_SUITE=output/ar_cases_peak
    T255_CASE=$(python -c "import json, sys; print(json.load(open(sys.argv[2] + '/ar_cases.json'))['cases'][int(sys.argv[1])]['id'])" "${SLURM_ARRAY_TASK_ID}" "$T255_AR_SUITE")
    export T255_CASE
    export T255_OUTPUT=output/ar_cases_peak_surface/${T255_CASE}
    if [[ "${1:-}" == lead144 ]]; then   # its own suite directory (a copy of ar_cases.json), no redirect
        unset T255_OUTPUT
        export T255_EXPERIMENT=lead144 T255_AR_SUITE=output/ar_cases_peak_lead144
    fi
    # lead144_l13: lead144 with jcm's 13-level initial state (t255_model.py: T255_INITIAL_LEVELS; user 2026-12-11),
    # into output/ar_cases_peak_lead144_l13/<case id> and output/fpv_lead144_l13/<case id>
    if [[ "${1:-}" == lead144_l13 ]]; then
        unset T255_OUTPUT
        export T255_EXPERIMENT=lead144 T255_AR_SUITE=output/ar_cases_peak_lead144_l13 T255_INITIAL_LEVELS=13
    fi
fi
export PYTHONPATH=/projects/$USER/SAFARI-AR-tools   # every mode: run_ar_peak.py imports ar_core_cost (ar_tools)
echo "peak suite case ${SLURM_ARRAY_TASK_ID}: ${T255_CASE}"
source ./data_paths.sh
export HF_HUB_OFFLINE=1
export PYTHONUNBUFFERED=1

echo "host $(hostname)  job ${SLURM_JOB_ID}  start $(date -Is)"
nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv
bash ./check_upstream.sh   # SAFARI-AR-experiments port: the env's editable upstream checkouts must be at the pins
# the unit tests check the default cost's tables (6-h window): run them without the cost switch
T255_AR_COST= T255_AR_WINDOW_H= T255_INITIAL_LEVELS= python -m pytest -q test_rank_ar_peaks_era5.py test_ar_landfall.py test_surface_flux_factors.py test_ar_core_cost.py
if [[ "${1:-}" == lead144 || "${1:-}" == lead144_l13 ]]; then   # test_fpv.py checks the default suite's tables: run it without the experiment
    T255_EXPERIMENT= T255_INITIAL_LEVELS= T255_AR_SUITE=output/ar_cases_peak python -m pytest -q test_fpv.py
fi
python run_ar_peak.py
echo "end $(date -Is)"

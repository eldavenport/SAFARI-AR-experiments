#!/bin/bash
# da_region_fpv.py: SAFARI-DA's saved lead144 gradient kept on a region (box | tropics | west), run forward by
# SAFARI-DA's own fpv_perturb.py from its saved states. One (case, lead, slab) per array task, SAFARI-DA's
# fpv_common.task index in the lead144 suite. Nothing in SAFARI-DA is written (fields on scratch, json here).
#
#   cd /projects/$USER/SAFARI-AR-experiments && sbatch --export=NONE --array=<tasks> supporting_info/da_region_fpv.sbatch <region>
#
# Resources as SAFARI-DA's fpv_perturb.sbatch on the full RTX (stage A's GPU, whose trajectory the states continue):
# forward only, 14.8 GiB GPU, ~23 GiB host; the 5-day lead took 25 min there (B_L120_t050.json wall_s 1487).
#SBATCH --job-name=da-region-fpv
#SBATCH --account=ucb-general
#SBATCH --partition=artxpro6000
#SBATCH --qos=gpu-normal
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gres=gpu:rtx_pro_6000:1
#SBATCH --cpus-per-task=6
#SBATCH --mem=64G
#SBATCH --time=01:30:00
#SBATCH --output=logs/%x.%A_%a.out

set -eo pipefail   # no -u: the conda/module shell functions reference unset variables
REGION=${1:?region: box, tropics or west}
HERE=/projects/$USER/SAFARI-AR-experiments
bash $HERE/jcm/check_upstream.sh
cd /projects/$USER/SAFARI-DA/jcm_jem_veros

module purge
module load miniforge
conda activate jcm-jem-veros
unset LD_LIBRARY_PATH   # CUDA/cuDNN come from the jax[cuda12] wheels

export T255_EXPERIMENT=lead144 T255_AR_SUITE=output/ar_cases_peak_lead144
T255_CASE=$(python -c "import sys, fpv_common; print(fpv_common.task(int(sys.argv[1]))[0])" "${SLURM_ARRAY_TASK_ID}")
export T255_CASE
source ./data_paths.sh
export HF_HUB_OFFLINE=1 PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1

echo "host $(hostname)  job ${SLURM_JOB_ID}  start $(date -Is)  task ${SLURM_ARRAY_TASK_ID}: ${T255_CASE}  region ${REGION}"
nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv
python $HERE/supporting_info/da_region_fpv.py "$REGION"
echo "end $(date -Is)"

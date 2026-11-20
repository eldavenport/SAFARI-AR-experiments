#!/bin/bash
# Stage-2 port check: fidelity_check.py on one lead144 case after run_ar_peak.sbatch lead144 has written it.
#
#   cd /projects/$USER/SAFARI-AR-experiments/jcm && sbatch --export=NONE --dependency=afterok:<gpu job> fidelity_check.sbatch pnw_2022-12-18
#
# Resources: reads one results.npz (~460 MB, key by key) and two A_gradient.npz (~30 MB each). acompile (short, light:
# SAFARI-DA CLAUDE.md rule 6), 2 CPUs at MaxMemPerCPU 3840 MB.
#SBATCH --job-name=ar-port-check
#SBATCH --account=ucb-general
#SBATCH --partition=acompile
#SBATCH --qos=compile
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=2
#SBATCH --mem=7680M
#SBATCH --time=00:20:00
#SBATCH --output=logs/%x.%j.out
set -eo pipefail
cd /projects/$USER/SAFARI-AR-experiments/jcm
/projects/$USER/software/anaconda/envs/jcm-jem-veros/bin/python fidelity_check.py "${1:?case id}"

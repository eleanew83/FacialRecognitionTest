#!/bin/bash
# Recover approved face geometry and build wider images before allocating a GPU.
#SBATCH --job-name=macaque_wide15_prepare
#SBATCH --account=LEMOINE-SL3-CPU
#SBATCH --partition=icelake
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=12G
#SBATCH --time=01:00:00
#SBATCH --mail-type=ALL,TIME_LIMIT
#SBATCH --mail-user=ylj20@cam.ac.uk
#SBATCH --output=/rds/user/ylj20/hpc-work/FacialRecognitionTest/animal-face-id/artifacts/ltr_logs/%j_wide15_prepare.out
#SBATCH --error=/rds/user/ylj20/hpc-work/FacialRecognitionTest/animal-face-id/artifacts/ltr_logs/%j_wide15_prepare.err

set -euo pipefail
source /rds/user/ylj20/hpc-work/venvs/macaque/bin/activate
unset PYTHONPATH
export PYTHONUNBUFFERED=1
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
export TMPDIR=/rds/user/ylj20/hpc-work/tmp
cd /rds/user/ylj20/hpc-work/FacialRecognitionTest/animal-face-id
python tools/build_reviewed_wide_dataset.py --workers 4 "$@"

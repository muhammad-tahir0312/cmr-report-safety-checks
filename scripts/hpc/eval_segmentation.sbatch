#!/bin/bash -l
# Evaluate saved batch masks on CPU; a dataset-scoped run writes a separate artifact.
#     DATASETS=ACDC sbatch scripts/hpc/eval_segmentation.sbatch
#     sbatch scripts/hpc/eval_segmentation.sbatch  # after every segmentation job finishes
#SBATCH --job-name=cmr-seg-eval
#SBATCH --partition=cpu-epyc
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --qos=normal
#SBATCH --time=08:00:00
#SBATCH --output=logs/%x-%j.out
source scripts/hpc/common.sh
export CMR_DEVICE=cpu
python -u scripts/eval_segmentation.py --config-file configs/hpc.yaml ${DATASETS:+--datasets $DATASETS}

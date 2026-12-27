#!/bin/bash -l
# Agent 1 batch: CineMA (acdc_sax, 3-seed ensemble) on all three datasets -> artifacts/masks.
# Resumable: subjects with all four files on disk are skipped.
#     sbatch scripts/hpc/segment.sbatch
#SBATCH --job-name=cmr-seg
#SBATCH --partition=gpu-a100
#SBATCH --gpus=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --qos=normal
#SBATCH --time=08:00:00
#SBATCH --output=logs/%x-%j.out
source scripts/hpc/common.sh
export CMR_DEVICE=cuda
for DS in ACDC MnMs MnMs2; do
  $CMR segment --dataset "$DS" --ckpt acdc_sax
done
for DS in ACDC MnMs MnMs2; do echo "$DS $(ls artifacts/masks/acdc_sax/$DS | wc -l) mask files"; done
echo "=== done $(date -Is)"

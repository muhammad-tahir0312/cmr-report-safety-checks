#!/bin/bash -l
# Everything that needs the data but no GPU and no LLM, into artifacts/ (hpc.yaml):
# manifest + label-order check, ground truth, the MedCPT index, vertical_slice (expert masks,
# template report) and the RQ4 corruption benchmark. Reading all 830 studies here also keeps
# /scr from purging them (the cluster forbids using `touch` for that).
#     sbatch scripts/hpc/prep.sbatch
#SBATCH --job-name=cmr-prep
#SBATCH --partition=cpu-epyc
#SBATCH --cpus-per-task=16
#SBATCH --mem=64G
#SBATCH --qos=normal
#SBATCH --time=08:00:00
#SBATCH --output=logs/%x-%j.out
source scripts/hpc/common.sh
export CMR_DEVICE=cpu OMP_NUM_THREADS=16

# Built locally from the guideline PDFs + JATS XML (sha256 466aed37..., 5,472 chunks).
mkdir -p artifacts/corpus
[ -f artifacts/corpus/chunks.jsonl ] || cp "$S/archive_cmr/cmr/artifacts/corpus/chunks.jsonl" artifacts/corpus/
sha256sum artifacts/corpus/chunks.jsonl

$CMR manifest
$CMR quantify --gt
python -u -c "from cmr import config, retrieve; retrieve.build_index(config.load('configs/hpc.yaml'))"
$CMR run --config vertical_slice
$CMR eval --config vertical_slice
$CMR corrupt
echo "=== done $(date -Is)"

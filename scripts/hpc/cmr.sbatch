#!/bin/bash -l
# Any cmr commands that need no LLM, on a CPU node, run in order (';'-separated):
#     ARGS="run --config vertical_slice;eval --config vertical_slice" sbatch scripts/hpc/cmr.sbatch
# (`sbatch --wrap` does not work here: it runs /bin/sh without `module`.)
#SBATCH --job-name=cmr
#SBATCH --partition=cpu-epyc
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --qos=normal
#SBATCH --time=04:00:00
#SBATCH --output=logs/%x-%j.out
source scripts/hpc/common.sh
export CMR_DEVICE=${CMR_DEVICE:-cpu}
IFS=';' read -ra cmds <<<"${ARGS:?set ARGS}"
for c in "${cmds[@]}"; do
  echo "=== cmr $c $(date -Is)"
  # shellcheck disable=SC2086
  $CMR $c
done
echo "=== done $(date -Is)"

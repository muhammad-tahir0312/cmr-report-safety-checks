#!/bin/bash -l
# Pull the paper's model list into /scr/user/$USER/ollama/models (CPU node: downloads only).
#     sbatch scripts/hpc/pull_models.sbatch
#     MODELS="qwen2.5:14b" sbatch scripts/hpc/pull_models.sbatch
#SBATCH --job-name=cmr-pull
#SBATCH --partition=cpu-epyc
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --qos=normal
#SBATCH --time=08:00:00
#SBATCH --output=logs/%x-%j.out
source scripts/hpc/common.sh
export CMR_DEVICE=cpu

# llama3.1:8b is the citation-support judge (cmr/attribution.py), never a generator.
for m in ${MODELS:-qwen2.5:14b qwen2.5:7b qwen2.5:72b gpt-oss:120b qwen3:14b gemma4:12b llama3.1:8b}; do
  # A transfer can hang for good. The hung connection lives in the server, so each try restarts
  # it; the download resumes from the partial file, so a bounded retry loses nothing.
  for try in 1 2 3 4 5 6; do
    echo "=== pull $m (try $try) $(date -Is)"
    ollama_up
    ok=0; timeout 1800 "$OLL" pull "$m" 2>&1 | tr '\r' '\n' | tail -2 && ok=1
    ollama_down
    [ "$ok" = 1 ] && break
  done
done
ollama_up && "$OLL" list

echo "=== done $(date -Is)"

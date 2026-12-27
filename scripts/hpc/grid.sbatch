#!/bin/bash -l
# LLM runs of configs/experiments.yaml on one A100, with this job's own ollama.
#     EXPS="gt_rag gt_no_rag" sbatch scripts/hpc/grid.sbatch
#     EXPS=gt_rag_gptoss120b LIMIT=5 sbatch --qos=short --time=01:00:00 scripts/hpc/grid.sbatch
#     EXPS="gt_rag_qwen3_14b gt_rag_gemma4_12b" LIMIT=3 DATASETS=ACDC sbatch scripts/hpc/grid.sbatch
# A LIMIT run is a runtime test: results.py will not report it (run.json records the limit).
# `--gpus=a100:1` asks for a whole 80 GB A100; a plain `--gpus=1` can land on a 40 GB MIG slice.
#SBATCH --job-name=cmr-grid
#SBATCH --partition=gpu-a100
#SBATCH --gpus=a100:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --qos=long
#SBATCH --time=3-00:00:00
#SBATCH --output=logs/%x-%j.out
source scripts/hpc/common.sh
export CMR_DEVICE=cuda
ollama_up
for EXP in ${EXPS:?set EXPS}; do
  MODEL=$(python -c "from cmr import config as c; print(c.load_experiment('$EXP', c.load('configs/hpc.yaml')).llm.model)" 2>/dev/null | tail -1)
  [ "$MODEL" = none ] || ollama_load_gpu "$MODEL" || exit 1
  echo "=== run $EXP ($MODEL) $(date -Is)"
  $CMR run --config "$EXP" ${LIMIT:+--limit $LIMIT} ${DATASETS:+--datasets $DATASETS}
  # eval reads the full config directory; a smoke test must never rewrite its metrics.
  if [ -z "${LIMIT:-}${DATASETS:-}" ]; then
    $CMR eval --config "$EXP" >"logs/eval-$EXP-${SLURM_JOB_ID}.json" || true
  fi
  "$OLL" stop "$MODEL" 2>/dev/null || true   # free the GPU for the next model
  # RQ3 citation support, judged by a fixed model that generates nothing (cmr/attribution.py).
  # Full runs only: a LIMIT run writes to runs/<id>_limit<N>, which `attribute` does not read.
  RETR=$(python -c "from cmr import config as c; print(c.load_experiment('$EXP', c.load('configs/hpc.yaml')).retrieval.mode)" 2>/dev/null | tail -1)
  if [ -z "${LIMIT:-}${DATASETS:-}" ] && [ "$RETR" != none ]; then
    JUDGE=$(python -c "from cmr import config as c; print(c.load('configs/hpc.yaml').evaluation.judge_model)" 2>/dev/null | tail -1)
    # No GPU for the judge: skip it (rerun `cmr attribute` later) rather than lose the next row.
    if ollama_load_gpu "$JUDGE"; then
      $CMR attribute --config "$EXP" || true
      "$OLL" stop "$JUDGE" 2>/dev/null || true
    fi
  fi
done
echo "=== done $(date -Is)"

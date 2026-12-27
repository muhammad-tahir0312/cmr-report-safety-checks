#!/bin/bash -l
# Is the cluster stack working? Fast test tier under py3.10, then this job's own ollama serving a
# schema-constrained completion. Run after any env, ollama or code change:
#     sbatch scripts/hpc/smoke.sbatch                                   # CPU node, qwen2.5:1.5b
#     SMOKE_MODEL=qwen2.5:14b sbatch -p gpu-a100 --gpus=1 scripts/hpc/smoke.sbatch
#SBATCH --job-name=cmr-smoke
#SBATCH --partition=cpu-epyc
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --qos=short
#SBATCH --time=01:00:00
#SBATCH --output=logs/%x-%j.out
source scripts/hpc/common.sh
export CMR_DEVICE=${CMR_DEVICE:-cpu}
set +e  # report every check, do not stop at the first failure

python -m pytest -q -m "not slow" -p no:cacheprovider -rf --tb=short 2>&1 | tail -40
ollama_up && ollama_load "${SMOKE_MODEL:-qwen2.5:1.5b}"
python - <<PY
from cmr import config
from cmr.cli import _ollama_digest
from cmr.llm import LLM
from cmr.types import GateResult
cfg = config.load("configs/hpc.yaml")
cfg["llm"] = dict(cfg["llm"]) | {"model": "${SMOKE_MODEL:-qwen2.5:1.5b}"}
llm = LLM(cfg)
print("base_url:", llm.client.base_url)
print("digest:", _ollama_digest(cfg))
print("ping:", llm.ping())
print("json_schema:", llm.complete_json("Reply in JSON.", "passed is true, no violations.", GateResult))
PY
echo "=== done $(date -Is)"

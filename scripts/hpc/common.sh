# Sourced by every scripts/hpc/*.sbatch. Run them from /scr/user/$USER/cmr on the login node:
#     sbatch scripts/hpc/<job>.sbatch
#
# The cluster's compute nodes (CPU and GPU) are glibc 2.17; the login node is 2.34. Two consequences:
#   - Python: env `cmr_e2e` (py3.10, torch 2.1.2+cu118, manylinux2014 wheels) is what imports
#     there. The code keeps py3.10 working for it (cmr/types.py, cmr/cli.py).
#   - Ollama: the stock binaries (bin/ollama and the lib/ollama/llama-server it spawns) need
#     glibc >= 2.34 and die at start. /scr/user/$USER/ollama_g217 is a copy of the install
#     whose ELF interpreter and rpath point at conda-forge's glibc 2.39 sysroot (env
#     `glibc239`; glibc 2.39 still runs on the nodes' 3.10 kernel). Rebuild after upgrading:
#         S=/scr/user/$USER G=$S/conda_envs/glibc239 T=$S/ollama_g217
#         L=$G/x86_64-conda-linux-gnu/sysroot/lib64
#         rm -rf $T && mkdir -p $T && cp -a $S/ollama/bin $S/ollama/lib $T/
#         for b in $T/bin/ollama $T/lib/ollama/llama-server $T/lib/ollama/llama-quantize; do
#           $G/bin/patchelf --set-interpreter $L/ld-linux-x86-64.so.2 \
#             --force-rpath --set-rpath "$L:$G/lib:\$ORIGIN" $b; done
set -eo pipefail
S=/scr/user/$USER
cd "$S/cmr"
module purge >/dev/null 2>&1 || true
module load miniconda/24.11.1
# shellcheck disable=SC1091
source "$(conda info --base)/etc/profile.d/conda.sh"
conda activate "$S/conda_envs/cmr_e2e"
set -u

# glibc 2.17's static TLS block runs out when pandas loads before pydantic_core, which then
# segfaults at import. Loading it first in every python of this env avoids that. Idempotent.
SC=$CONDA_PREFIX/lib/python3.10/site-packages/sitecustomize.py
grep -qs pydantic_core "$SC" || echo "import pydantic_core  # scripts/hpc/common.sh: glibc 2.17 static TLS" >>"$SC"

# Parquet: pyarrow 14.0.2-20.0.0 need GLIBC_2.25, 21 has no manylinux2014 wheel and the installed
# 25 fails to import here, so pandas falls back to fastparquet (installed in cmr_e2e).
export CMR_DATA_ROOT=$S/cardio_dataset
export HF_HOME=$S/hf_cache HUGGINGFACE_HUB_CACHE=$S/hf_cache/hub
export LD_LIBRARY_PATH="$CONDA_PREFIX/lib:${LD_LIBRARY_PATH:-}"
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export OLLAMA_MODELS=${OLLAMA_MODELS:-$S/ollama/models}
# Ollama's default context depends on VRAM (4096 on a CPU node), so pin it for every node.
# Recorded in run.json (cli.write_provenance) because it can change outputs.
export OLLAMA_CONTEXT_LENGTH=${OLLAMA_CONTEXT_LENGTH:-16384}
CMR="python -u -m cmr.cli --config-file configs/hpc.yaml"

echo "=== $(hostname) job ${SLURM_JOB_ID:-none} $(date -Is) $(ldd --version | head -1)"
# The cluster sets OMP_NUM_THREADS=1 inside jobs and GNU nproc obeys it, so a 4-CPU job
# "has" 1 CPU by nproc. The real affinity (Cpus_allowed_list) is the allocation.
NCPU=$(env -u OMP_NUM_THREADS nproc)
echo "=== cpus: slurm ${SLURM_CPUS_PER_TASK:-?}, usable $NCPU, OMP_NUM_THREADS=${OMP_NUM_THREADS:-unset}"
echo "=== code $(python -c 'from cmr.cli import _git_sha; print(_git_sha())' 2>/dev/null)"
command -v nvidia-smi >/dev/null && nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv,noheader || true

# Start this job's own ollama on a per-job port (two jobs can share a node), wait until it
# answers, and stop it when the job exits. Never on the login node.
ollama_up() {
  local port=$((20000 + ${SLURM_JOB_ID:-0} % 20000))
  export OLLAMA_HOST=127.0.0.1:$port CMR_OLLAMA_BASE_URL=http://127.0.0.1:$port/v1
  # llama-server otherwise starts one thread per core of the node, not of the job, and even a
  # short prompt can time out. It reads this env.
  export LLAMA_ARG_THREADS=$NCPU LLAMA_ARG_THREADS_BATCH=$NCPU
  OLL="$S/ollama_g217/bin/ollama"
  local G=$S/conda_envs/glibc239
  # The rpath alone is not enough: libggml*.so carry RUNPATH=$ORIGIN, which makes the loader
  # skip the binary's rpath for their dependencies and pick the host's /lib64/libdl.so.2.
  # ollama passes this on to the llama-server it spawns (prepending its own lib dirs).
  LD_LIBRARY_PATH="$G/x86_64-conda-linux-gnu/sysroot/lib64:$G/lib" \
    "$OLL" serve >"logs/ollama-${SLURM_JOB_ID:-x}.log" 2>&1 &
  OLLAMA_PID=$!
  trap 'kill $OLLAMA_PID 2>/dev/null || true' EXIT
  for _ in $(seq 60); do
    "$OLL" list >/dev/null 2>&1 && { echo "=== ollama up on :$port"; return 0; }
    sleep 2
  done
  echo "ollama did not start; see logs/ollama-${SLURM_JOB_ID:-x}.log" >&2
  tail -20 "logs/ollama-${SLURM_JOB_ID:-x}.log" >&2
  return 1
}

# Stop this job's ollama and wait for it to exit: two servers on one partial download
# corrupt the model store.
ollama_down() {
  kill "$OLLAMA_PID" 2>/dev/null || true
  wait "$OLLAMA_PID" 2>/dev/null || true
}

# Load a model before the first timed request: cold loads from /scr take minutes for large
# models, longer than `cmr doctor`'s 30 s ping or a request's timeout.
ollama_load() {
  echo "=== loading $1 $(date -Is)"
  # LD_LIBRARY_PATH cleared: with the env's lib/ first, the system curl loads conda's libcurl
  # and fails (exit 4).
  LD_LIBRARY_PATH= curl -sS --max-time 1800 "http://$OLLAMA_HOST/api/generate" -d "{\"model\": \"$1\", \"keep_alive\": -1}" \
    | head -c 300; echo
  "$OLL" ps
}

# GPU jobs: the model must be 100% on the GPU. If GPU discovery hits ollama's 30 s watchdog
# (slow /scr), ollama silently runs on the CPU. A restart re-runs discovery with the libraries
# cached; after 3 tries, fail.
ollama_load_gpu() {
  for try in 1 2 3; do
    ollama_load "$1"
    "$OLL" ps | awk -v model="$1" '$1 == model && /100% GPU/ {ok=1} END {exit !ok}' && return 0
    echo "=== $1 not on the GPU (try $try); restarting ollama" >&2
    ollama_down; ollama_up || return 1
  done
  echo "=== $1 never reached the GPU; see logs/ollama-${SLURM_JOB_ID:-x}.log" >&2
  return 1
}

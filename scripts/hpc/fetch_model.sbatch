#!/bin/bash -l
# Fetch one ollama model from the registry with curl: byte-exact resume (-C -), a stall abort,
# a size + sha256 check per blob, then the manifest. Use instead of `ollama pull` for large
# models: ollama's resume can truncate a partial download and leave a corrupt blob.
#     MODEL=qwen2.5:72b sbatch scripts/hpc/fetch_model.sbatch
#SBATCH --job-name=cmr-fetch
#SBATCH --partition=cpu-epyc
#SBATCH --cpus-per-task=2
#SBATCH --mem=8G
#SBATCH --qos=normal
#SBATCH --time=08:00:00
#SBATCH --output=logs/%x-%j.out
source scripts/hpc/common.sh
name=${MODEL%%:*} tag=${MODEL#*:}
R=https://registry.ollama.ai/v2/library/$name
mf=$(mktemp)
# System curl with LD_LIBRARY_PATH cleared (the env's libcurl breaks it). A transfer under
# 100 kB/s for 120 s is aborted and resumed.
c() { LD_LIBRARY_PATH= curl -fsSL --retry 5 --retry-delay 10 --speed-time 120 --speed-limit 100000 "$@"; }
c -H "Accept: application/vnd.docker.distribution.manifest.v2+json" "$R/manifests/$tag" -o "$mf"
blobs=$(python -c 'import json,sys; m=json.load(open(sys.argv[1])); print(" ".join(b["digest"] + "=" + str(b["size"]) for b in [m["config"], *m["layers"]]))' "$mf")
for b in $blobs; do
  dg=${b%%=*} size=${b#*=}
  f=$OLLAMA_MODELS/blobs/${dg/:/-}
  if [ -f "$f" ] && [ "$(stat -c %s "$f")" = "$size" ]; then echo "have $dg"; continue; fi
  for try in $(seq 30); do
    c -C - -o "$f.curl" "$R/blobs/$dg" && break
    echo "curl try $try stopped at $(stat -c %s "$f.curl" 2>/dev/null || echo 0) of $size bytes; resuming"
  done
  [ "$(stat -c %s "$f.curl")" = "$size" ] || { echo "SIZE MISMATCH $dg"; exit 1; }
  [ "$(sha256sum "$f.curl" | cut -d' ' -f1)" = "${dg#sha256:}" ] || { echo "SHA256 MISMATCH $dg"; rm -f "$f.curl"; exit 1; }
  mv "$f.curl" "$f" && echo "ok $dg ($size bytes, sha256 verified) $(date -Is)"
done
mkdir -p "$OLLAMA_MODELS/manifests/registry.ollama.ai/library/$name"
cp "$mf" "$OLLAMA_MODELS/manifests/registry.ollama.ai/library/$name/$tag"
echo "=== done $(date -Is)"

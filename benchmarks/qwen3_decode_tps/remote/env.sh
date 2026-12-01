# On the instance: `source env.sh` before any download, install, compile or benchmark.
# Stops if the data volume is not mounted, so large files cannot land on the temporary system disk.
if ! mountpoint -q /mnt/tps; then
  echo "ERROR: /mnt/tps is not mounted; run mount_volume.sh first" >&2
  return 1 2>/dev/null || exit 1
fi
export TPS_ROOT=/mnt/tps
export MODELS_DIR=$TPS_ROOT/models
export HF_HOME=$TPS_ROOT/hf
export VLLM_CACHE_ROOT=$TPS_ROOT/vllm-cache      # compiled graphs: <root>/neuron/compile_cache
export PIP_CACHE_DIR=$TPS_ROOT/pip-cache
export XDG_CACHE_HOME=$TPS_ROOT/cache
export TMPDIR=$TPS_ROOT/tmp
export RESULTS_DIR=$TPS_ROOT/results
export PROFILES_DIR=$TPS_ROOT/profiles

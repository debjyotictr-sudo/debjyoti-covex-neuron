#!/usr/bin/env bash
# On Trainium: does the stock plugin decode faster with a smaller context limit?
#   bash ctx_test.sh <run name>
# Stock plugin, concurrency 8, the first 64 workload prompts, 3 runs each at max-model-len 16384, then 4096.
# Everything else is the experiment of plan_setup.sh. This is a server setting, not a patch speedup.
set -euo pipefail
HERE="$(cd "$(dirname "$0")" && pwd)"
. "$HERE/env.sh"
. "$HERE/plan_setup.sh"
NAME="${1:?run name required}"
export VLLM_VENV="${VLLM_VENV:-/opt/aws_neuronx_venv_pytorch_inference_vllm_0_29_0_1_2_0}"
MODEL_DIR="$MODELS_DIR/${PLAN_MODEL//\//--}"
WORKLOAD="$TPS_ROOT/workload/v1"
LIMITS="16384 4096"
PROMPTS=64
URL="http://127.0.0.1:8000"
OUT="$RESULTS_DIR/$NAME"
[ ! -e "$OUT" ] || { echo "ERROR: $OUT exists; choose a new run name"; exit 1; }
step() { echo; echo "== [$(date -u +%H:%M:%S) UTC] $*"; }

step "0. preconditions"
for f in "$MODEL_DIR/config.json" "$WORKLOAD/rollouts.jsonl"; do
  [ -f "$f" ] || { echo "ERROR: missing $f"; exit 1; }
done
mkdir -p "$OUT"
head -n "$PROMPTS" "$WORKLOAD/rollouts.jsonl" > "$OUT/prompts.jsonl"
[ "$(wc -l < "$OUT/prompts.jsonl")" = "$PROMPTS" ] || { echo "ERROR: expected $PROMPTS prompts"; exit 1; }
bash "$HERE/apply_patch.sh" "$VLLM_VENV" --stock | tee "$OUT/patch.txt"
. "$VLLM_VENV/bin/activate"
"$VLLM_VENV/bin/python" "$HERE/check_setup.py" "$MODEL_DIR" "$PLAN_INSTANCE" "$PLAN_VLLM" "$PLAN_VLLM_NEURON" \
  "$PLAN_MODEL_REVISION" "$PLAN_MODEL" "$PLAN_MODEL_SHAPE" | tee "$OUT/setup_check.txt"
bash "$HERE/pin_versions.sh" > "$OUT/versions.txt" 2>&1 || true
export TORCH_DEVICE_BACKEND_AUTOLOAD=0 VLLM_NEURON_LOG_LEVEL=INFO
unset VLLM_NEURON_QWEN3_INKERNEL_KV VLLM_NEURON_QWEN3_FUSE_MLP_NORM VLLM_NEURON_DISABLE_NKI_KERNELS NKILIB_FORCE_BUNDLED_LIBRARY

SERVER_PID=""
stop_server() { [ -z "$SERVER_PID" ] || { kill "$SERVER_PID" 2>/dev/null || true; wait "$SERVER_PID" 2>/dev/null || true; SERVER_PID=""; }; }
trap stop_server EXIT

for len in $LIMITS; do
  D="$OUT/ctx$len"; mkdir -p "$D"
  # 16384 reuses the stock compile cache of the earlier runs; 4096 needs its own
  if [ "$len" = "$PLAN_MAX_MODEL_LEN" ]; then export VLLM_CACHE_ROOT="$TPS_ROOT/vllm-cache-qwen3-stock"
  else export VLLM_CACHE_ROOT="$TPS_ROOT/vllm-cache-qwen3-stock-ctx$len"; fi
  ARGS=("${PLAN_SERVER_ARGS[@]}")
  for i in "${!ARGS[@]}"; do [ "${ARGS[$i]}" != "--max-model-len" ] || ARGS[$((i + 1))]=$len; done
  SERVER=(vllm serve "$MODEL_DIR" --port 8000 "${ARGS[@]}" --additional-config "{\"neuron_config\":$PLAN_NEURON_CONFIG}")
  printf '%q ' "${SERVER[@]}" > "$D/server_command.txt"
  grep -q -- "--max-model-len $len " "$D/server_command.txt" || { echo "ERROR: the server command does not use $len"; exit 1; }
  step "max-model-len $len: starting server"
  "${SERVER[@]}" > "$D/server.log" 2>&1 &
  SERVER_PID=$!
  DEADLINE=$(( $(date +%s) + ${SERVER_WAIT_MIN:-35} * 60 ))
  until curl -sf "$URL/health" >/dev/null 2>&1; do
    kill -0 "$SERVER_PID" 2>/dev/null || { echo "ERROR: server exited"; tail -40 "$D/server.log"; exit 1; }
    [ "$(date +%s)" -lt "$DEADLINE" ] || { echo "ERROR: server not ready in time"; exit 1; }
    sleep 10
  done
  step "max-model-len $len: server ready"
  for r in $(seq "$PLAN_RUNS"); do
    vllm bench serve --backend vllm --base-url "$URL" --model "$MODEL_DIR" \
      --dataset-name custom --dataset-path "$OUT/prompts.jsonl" --custom-output-len -1 --disable-shuffle \
      --num-prompts "$PROMPTS" --max-concurrency 8 --ignore-eos --temperature 1.0 --seed "$r" \
      --percentile-metrics ttft,tpot,itl --metric-percentiles 50,95,99 \
      --save-result --save-detailed --result-dir "$D" --result-filename "bench_c8_r$r.json" > "$D/bench_c8_r$r.log" 2>&1
    got=$(python -c 'import json,sys; d=json.load(open(sys.argv[1])); print("TPS=%.1f ITL_ms=%.3f completed=%s" % (d["output_throughput"], d["mean_itl_ms"], d["completed"]))' "$D/bench_c8_r$r.json" 2>/dev/null || echo unknown)
    echo "RUN DONE $(date -u +%H:%M:%S) UTC  max-model-len=$len run=$r $got"
  done
  stop_server
  step "summary so far"
  python "$HERE/ctx_summary.py" "$OUT" "$PLAN_RUNS" || echo "ERROR: summary failed"
done
step "done"

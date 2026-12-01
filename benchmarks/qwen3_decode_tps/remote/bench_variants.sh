#!/usr/bin/env bash
# On the instance: run each setting with the experiment defined in plan_setup.sh.
#   MODEL_DIR=... VLLM_VENV=... WORKLOAD=<dir from build_rollouts.py> bash bench_variants.sh <run-name>
# VARIANTS (default "stock base kv"), stock first:
#   stock     the plugin as installed, patch removed: the baseline
#   base      patched plugin with every new setting off (must behave like stock)
#   kv        K1;  mlp, both: the fused MLP norm
#   nokernel, bundled   greedy-only fallback checks (plan section 6, item 8)
# Optional: SERVER_WAIT_MIN (90). The instance type, versions and model are checked first.
# A patched variant is not benchmarked unless the server log shows that the expected paths were traced.
set -euo pipefail
HERE="$(cd "$(dirname "$0")" && pwd)"
. "$HERE/env.sh"
. "$HERE/plan_setup.sh"
# the one allowed override, for a session that covers only some concurrency levels
[ -z "${BENCH_CONCURRENCY:-}" ] || PLAN_CONCURRENCY="$BENCH_CONCURRENCY"
NAME="${1:?run name required}"
: "${MODEL_DIR:?}" "${VLLM_VENV:?}" "${WORKLOAD:?}"
VARIANTS="${VARIANTS:-stock base kv}"
URL="http://127.0.0.1:8000"
OUT="$RESULTS_DIR/$NAME"
[ ! -e "$OUT" ] || { echo "ERROR: $OUT exists; choose a new run name"; exit 1; }
case "$VARIANTS " in "stock "*) ;; *) echo "ERROR: VARIANTS must start with stock (the baseline)"; exit 1 ;; esac
lines() { wc -l < "$1" | tr -d ' '; }
[ -f "$WORKLOAD/rollouts.jsonl" ] && [ "$(lines "$WORKLOAD/rollouts.jsonl")" = "$PLAN_NUM_PROMPTS" ] \
  || { echo "ERROR: $WORKLOAD/rollouts.jsonl must hold $PLAN_NUM_PROMPTS prompts"; exit 1; }
[ -f "$WORKLOAD/greedy_64.jsonl" ] && [ "$(lines "$WORKLOAD/greedy_64.jsonl")" = "$PLAN_GREEDY_PROMPTS" ] \
  || { echo "ERROR: $WORKLOAD/greedy_64.jsonl must hold $PLAN_GREEDY_PROMPTS prompts"; exit 1; }
mkdir -p "$OUT"
cp "$WORKLOAD/manifest.json" "$OUT/workload_manifest.json"
(cd "$WORKLOAD" && sha256sum rollouts.jsonl greedy_64.jsonl) > "$OUT/workload.sha256"
. "$VLLM_VENV/bin/activate"
"$VLLM_VENV/bin/python" "$HERE/check_setup.py" "$MODEL_DIR" "$PLAN_INSTANCE" "$PLAN_VLLM" "$PLAN_VLLM_NEURON" \
  "$PLAN_MODEL_REVISION" "$PLAN_MODEL" "$PLAN_MODEL_SHAPE" | tee "$OUT/setup_check.txt"
bash "$HERE/pin_versions.sh" > "$OUT/versions.txt" 2>&1 || true
export TORCH_DEVICE_BACKEND_AUTOLOAD=0 VLLM_NEURON_LOG_LEVEL=INFO

SERVER_PID=""
stop_server() { [ -z "$SERVER_PID" ] || { kill "$SERVER_PID" 2>/dev/null || true; wait "$SERVER_PID" 2>/dev/null || true; SERVER_PID=""; }; }
trap stop_server EXIT
BENCHED=""

for v in $VARIANTS; do
  unset VLLM_NEURON_QWEN3_INKERNEL_KV VLLM_NEURON_QWEN3_FUSE_MLP_NORM VLLM_NEURON_DISABLE_NKI_KERNELS NKILIB_FORCE_BUNDLED_LIBRARY
  kv=0; fm=0; bench=1; path=kernel; patched=1
  case $v in
    stock) patched=0; path=none ;;
    base) ;; kv) kv=1 ;; mlp) fm=1 ;; both) kv=1; fm=1 ;;
    nokernel) bench=0; path=torch_fallback; export VLLM_NEURON_DISABLE_NKI_KERNELS=1 ;;
    bundled)  bench=0; export NKILIB_FORCE_BUNDLED_LIBRARY=true ;;
    *) echo "ERROR: unknown variant $v"; exit 1 ;;
  esac
  [ $kv = 1 ] && export VLLM_NEURON_QWEN3_INKERNEL_KV=1
  [ $fm = 1 ] && export VLLM_NEURON_QWEN3_FUSE_MLP_NORM=1
  export VLLM_CACHE_ROOT="$TPS_ROOT/vllm-cache-qwen3-$v"
  D="$OUT/$v"; mkdir -p "$D"
  if [ $patched = 1 ]; then
    bash "$HERE/apply_patch.sh" "$VLLM_VENV" > "$D/patch.txt"
  else
    bash "$HERE/apply_patch.sh" "$VLLM_VENV" --stock > "$D/patch.txt"
  fi
  python "$HERE/which_nkilib.py" > "$D/nkilib.txt" 2>&1 || true
  SERVER=(vllm serve "$MODEL_DIR" --port 8000 "${PLAN_SERVER_ARGS[@]}"
          --additional-config "{\"neuron_config\":$PLAN_NEURON_CONFIG}")
  printf '%q ' "${SERVER[@]}" > "$D/server_command.txt"
  echo "== $v: starting server"
  "${SERVER[@]}" > "$D/server.log" 2>&1 &
  SERVER_PID=$!
  DEADLINE=$(( $(date +%s) + ${SERVER_WAIT_MIN:-90} * 60 ))
  until curl -sf "$URL/health" >/dev/null 2>&1; do
    kill -0 "$SERVER_PID" 2>/dev/null || { echo "ERROR: server exited"; tail -40 "$D/server.log"; exit 1; }
    [ "$(date +%s)" -lt "$DEADLINE" ] || { echo "ERROR: server not ready in time"; exit 1; }
    sleep 10
  done
  # greedy outputs: 64 prompts x 512 tokens (plan section 6, item 4)
  MAX_TOKENS=$PLAN_GREEDY_TOKENS python "$HERE/greedy_outputs.py" record "$URL" "$MODEL_DIR" "$WORKLOAD/greedy_64.jsonl" "$D/greedy.jsonl"

  # path gate (the stock plugin writes none of these lines)
  has() { grep -qF "$1" "$D/server.log"; }
  bad=""
  if [ $path = kernel ]; then
    has "[attention_decode] path=torch_fallback" && bad="$bad torch-fallback-attention"
    has "[attention_decode] path=kernel" || bad="$bad no-kernel-path-line"
  elif [ $path = torch_fallback ]; then
    has "[attention_decode] path=torch_fallback" || bad="$bad expected-torch-fallback-line"
  fi
  for pair in "inkernel_kv_update:$kv" "fused_mlp_norm:$fm"; do
    if has "[qwen3_decode] active=${pair%:*}"; then seen=1; else seen=0; fi
    [ $seen = "${pair#*:}" ] || bad="$bad ${pair%:*}-expected-${pair#*:}-got-$seen"
  done
  if [ -n "$bad" ]; then
    echo "PATH CHECK FAILED for $v:$bad" | tee "$D/path_check.txt"
    grep -F -e "[attention_decode]" -e "[qwen3_decode]" "$D/server.log" | head -20 || true
    exit 1
  fi
  echo "PATH CHECK OK" > "$D/path_check.txt"

  if [ "$v" != stock ]; then
    # kv keeps the same math and only changes who writes the cache, so its outputs must match exactly.
    need=0.95; [ "$v" = kv ] && need=1.0
    if ! python "$HERE/results_metrics.py" greedy "$OUT/stock/greedy.jsonl" "$D/greedy.jsonl" "$need" | tee "$D/greedy_check.txt"; then
      # no speed test for a setting whose output check failed; the greedy-only variants just report
      [ $bench = 0 ] || { echo "OUTPUT CHECK FAILED for $v: not benchmarking it"; exit 1; }
    fi
  fi
  if [ $bench = 1 ]; then
    for c in $PLAN_CONCURRENCY; do
      for r in $(seq "$PLAN_RUNS"); do
        # --custom-output-len -1 keeps each prompt's own output length (the default, 256, overrides it);
        # --save-detailed keeps per-request timings, needed for E2E latency
        vllm bench serve --backend vllm --base-url "$URL" --model "$MODEL_DIR" \
          --dataset-name custom --dataset-path "$WORKLOAD/rollouts.jsonl" --custom-output-len -1 --disable-shuffle \
          --num-prompts "$PLAN_NUM_PROMPTS" --max-concurrency "$c" --ignore-eos --temperature 1.0 --seed "$r" \
          --percentile-metrics ttft,tpot,itl --metric-percentiles 50,95,99 \
          --save-result --save-detailed --result-dir "$D" --result-filename "bench_c${c}_r$r.json" > "$D/bench_c${c}_r$r.log" 2>&1
        tps=$(python -c 'import json,sys; print(round(json.load(open(sys.argv[1]))["output_throughput"], 1))' "$D/bench_c${c}_r$r.json" 2>/dev/null || echo unknown)
        echo "RUN DONE $(date -u +%H:%M:%S) UTC  $v concurrency=$c run=$r TPS=$tps"
      done
    done
    BENCHED="$BENCHED $v"
  fi
  stop_server
done
# what the report generator needs
PLAN_NEURON_CONFIG="$PLAN_NEURON_CONFIG" BENCHED="$BENCHED" OUT="$OUT" \
  python "$HERE/write_meta.py" "$PLAN_INSTANCE" "$PLAN_MODEL" "$PLAN_VLLM" "$PLAN_VLLM_NEURON" "$PLAN_TP" \
  "$PLAN_MAX_MODEL_LEN" "$PLAN_MAX_NUM_SEQS"
python "$HERE/results_metrics.py" summary "$OUT" "$BENCHED" "$PLAN_CONCURRENCY" "$PLAN_RUNS" "$WORKLOAD/rollouts.jsonl"

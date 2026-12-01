#!/usr/bin/env bash
# On the instance: record what is installed (plan section a, "Version pinning"). Installs nothing.
#   bash pin_versions.sh
set -uo pipefail
. "$(dirname "$0")/env.sh" || exit 1
OUT="$RESULTS_DIR/versions_$(date -u +%Y%m%dT%H%M%SZ).txt"
{
  TOKEN=$(curl -s -X PUT http://169.254.169.254/latest/api/token -H 'X-aws-ec2-metadata-token-ttl-seconds: 60')
  echo "instance type: $(curl -s -H "X-aws-ec2-metadata-token: $TOKEN" http://169.254.169.254/latest/meta-data/instance-type)"
  echo "== neuron-ls";      neuron-ls 2>&1
  echo "== build_info";     cat /opt/aws/neuron/build_info 2>&1
  echo "== neuron packages (apt)"; dpkg -l 2>/dev/null | grep -i neuron | awk '{print $2, $3}'
  shopt -s nullglob
  for v in /opt/aws_neuronx_venv* "$TPS_ROOT"/venvs/*; do
    [ -x "$v/bin/python" ] || continue
    echo "== venv $v"
    "$v/bin/python" -m pip list 2>/dev/null | grep -Ei "vllm|neuron|nki|torch|transformers|numpy"
  done
} | tee "$OUT"
echo "saved $OUT"

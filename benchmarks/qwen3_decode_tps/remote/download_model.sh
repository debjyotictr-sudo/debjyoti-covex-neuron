#!/usr/bin/env bash
# On the instance: download one model at a fixed commit onto the data volume.
#   bash download_model.sh <org/model> <40-character commit hash>
# Gated model: run `read -rs HF_TOKEN; export HF_TOKEN` first. Do not save the token to a file.
set -euo pipefail
. "$(dirname "$0")/env.sh"
REPO="${1:?model id required}"
REV="${2:?commit hash required, from the commit history on the model page}"
[[ "$REV" =~ ^[0-9a-f]{40}$ ]] || { echo "ERROR: use the full commit hash, not a branch name"; exit 1; }
TOOLS=$TPS_ROOT/venvs/tools
[ -x "$TOOLS/bin/hf" ] || { python3 -m venv "$TOOLS" && "$TOOLS/bin/pip" install -q huggingface_hub; }
OUT="$MODELS_DIR/${REPO//\//--}"
"$TOOLS/bin/hf" download "$REPO" --revision "$REV" --local-dir "$OUT"
(cd "$OUT" && find . -type f ! -path './.cache/*' ! -name SHA256SUMS -print0 | sort -z | xargs -0 sha256sum > SHA256SUMS)
printf '%s %s\n' "$REPO" "$REV" > "$RESULTS_DIR/model_${REPO//\//--}.txt"
du -sh "$OUT"

#!/usr/bin/env bash
# On the instance: apply the patch to the vllm_neuron installed in one environment.
# It applies only if the three target files are exactly the 0.29.0.1.2.0 files it was made for.
#   bash apply_patch.sh <vllm venv>            # apply
#   bash apply_patch.sh <vllm venv> --stock    # make sure the files are the original ones
set -euo pipefail
HERE="$(cd "$(dirname "$0")" && pwd)"
PATCHES="$(dirname "$HERE")/patches"
VENV="${1:?path to the vLLM environment required}"
PKG=$("$VENV/bin/python" -c 'import importlib.util; print(importlib.util.find_spec("vllm_neuron").submodule_search_locations[0])')
SITE="$(dirname "$PKG")"
SUDO=""; [ -w "$PKG/envs.py" ] || SUDO="sudo"
echo "vllm_neuron: $PKG"

is() { (cd "$SITE" && sha256sum --status -c "$PATCHES/$1"); }
refuse() {
  echo "ERROR: the installed files differ from the version this patch was made for; nothing changed:"
  (cd "$SITE" && sha256sum -c "$PATCHES/base_files.sha256") || true
  exit 1
}
if [ "${2:-}" = "--stock" ]; then
  if is base_files.sha256; then echo "stock files"
  elif is patched_files.sha256; then
    $SUDO patch -d "$SITE" -p1 -R -s < "$PATCHES/qwen3_decode_flags.patch"
    is base_files.sha256 && echo "reverted to stock files"
  else refuse; fi
elif is patched_files.sha256; then
  echo "already patched"
elif is base_files.sha256; then
  $SUDO patch -d "$SITE" -p1 -s < "$PATCHES/qwen3_decode_flags.patch"
  is patched_files.sha256 && echo "patched (both new settings are off by default)"
else
  refuse
fi

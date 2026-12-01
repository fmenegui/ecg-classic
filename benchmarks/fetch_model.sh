#!/usr/bin/env bash
# Download a model for an evaluation workflow, from a training run's artifact or from a public
# release of fmenegui/ecgdig-models, into DIR:
#   bash benchmarks/fetch_model.sh RUN_ID DIR          # gh run download (artifacts expire in 30-60 days)
#   bash benchmarks/fetch_model.sh release:TAG DIR     # gh release download (kept)
# Release assets are renamed to the names the workflows look for in a run artifact:
# row.onnx -> trace_seg.onnx and row.json -> meta.json (row networks); page_best.onnx and
# dewarp_best.onnx keep their names.
set -euo pipefail
src="$1"; dir="$2"
mkdir -p "$dir"
if [ "${src#release:}" != "$src" ]; then
  tag="${src#release:}"
  case "$tag" in (*[!A-Za-z0-9._-]*|'') echo "bad release tag: $tag"; exit 1;; esac
  gh release download "$tag" -R "${ECGDIG_MODELS_REPO:-fmenegui/ecgdig-models}" -D "$dir" -p '*.onnx' -p '*.json'
  [ -f "$dir/row.onnx" ] && mv "$dir/row.onnx" "$dir/trace_seg.onnx"
  [ -f "$dir/row.json" ] && mv "$dir/row.json" "$dir/meta.json"
else
  case "$src" in (*[!0-9]*|'') echo "run id must be a number or release:<tag>: $src"; exit 1;; esac
  gh run download "$src" -D "$dir"
fi
find "$dir" -type f | sed 's/^/  /'

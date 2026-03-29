#!/usr/bin/env bash
# Run from cube_inv/: copy CSV data and best-params stubs from parent Cube_inv_project.
set -euo pipefail
HERE="$(cd "$(dirname "$0")" && pwd)"
ROOT="$(cd "$HERE/.." && pwd)"
mkdir -p "$HERE/data/datasets" "$HERE/data/targets" "$HERE/models"
cp -v "$ROOT/datasets/"*.csv "$HERE/data/datasets/" 2>/dev/null || {
  echo "No CSV in $ROOT/datasets — copy datasets manually."
  exit 1
}
cp -v "$ROOT/targets/"*.csv "$HERE/data/targets/" 2>/dev/null || true
cp -v "$ROOT/models/best_params_"*.txt "$HERE/models/" 2>/dev/null || true
echo "Done. Train models to add best_model.pt under models/<descriptor>/..."

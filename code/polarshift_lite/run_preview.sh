#!/usr/bin/env bash
set -euo pipefail

export BASE="${BASE:-/home/tahiti/PolarShift}"
export CODE="$BASE/code/polarshift_lite"
export PY="$BASE/.polars_env/bin/python"
export DATA_ROOT="$BASE/raw/global_sentinel2_snow/extracted"
export OUT="$BASE/preview_final"

"$PY" "$CODE/scripts/01_preview.py" \
  --root "$DATA_ROOT" \
  --out "$OUT" \
  --n 8 \
  --seed 42

echo "Preview saved:"
echo "  $OUT/CONTACT_SHEET.png"

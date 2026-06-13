#!/usr/bin/env bash
set -euo pipefail

export BASE=/home/tahiti/PolarShift
export CODE=$BASE/code/polarshift_lite
export DATA_ROOT=$BASE/raw/global_sentinel2_snow/extracted
export RUNS=$BASE/runs_polarshift_smoke3
export MANIFEST=$CODE/data/manifest.csv
export PY=$BASE/.polars_env/bin/python

mkdir -p "$RUNS" "$CODE/data"

echo "BASE      = $BASE"
echo "CODE      = $CODE"
echo "DATA_ROOT = $DATA_ROOT"
echo "RUNS      = $RUNS"

# ------------------------------------------------------------
# 0. Create env if missing
# ------------------------------------------------------------
if [ ! -x "$PY" ]; then
  echo
  echo "[0] .polars_env not found. Creating it..."
  BASE="$BASE" PYTHONNOUSERSITE=1 bash "$CODE/setup_env.sh"
fi

echo
echo "[1] Check Python env..."
PYTHONNOUSERSITE=1 "$PY" -s - <<'PY'
import sys, torch, numpy, tifffile
print("PYTHON:", sys.executable)
print("TORCH :", torch.__version__, "cuda:", torch.cuda.is_available())
print("NUMPY :", numpy.__version__, numpy.__file__)
print("TIFF  :", tifffile.__version__, tifffile.__file__)
PY

# ------------------------------------------------------------
# 1. Manifest
# ------------------------------------------------------------
echo
echo "[2] Build manifest..."
PYTHONNOUSERSITE=1 "$PY" -s "$CODE/scripts/00_make_manifest.py" \
  --root "$DATA_ROOT" \
  --out "$MANIFEST" \
  --seed 42

# ------------------------------------------------------------
# 2. One tiny run helper
# ------------------------------------------------------------
run_one () {
  local model="$1"
  local split="$2"
  local frac="$3"
  local banddrop="$4"
  local seed="$5"

  local bdtag="nobanddrop"
  local bdarg=""
  if [ "$banddrop" = "1" ]; then
    bdtag="banddrop"
    bdarg="--banddrop"
  fi

  local frac_tag
  frac_tag=$(printf "%.2f" "$frac" | sed 's/0\.//; s/1\.00/100/; s/\.//g')

  local name="${model}_${split}_frac${frac_tag}_${bdtag}_seed${seed}"
  local out="$RUNS/$name"

  echo
  echo "============================================================"
  echo "SMOKE RUN: $name"
  echo "============================================================"

  rm -rf "$out"

  PYTHONNOUSERSITE=1 "$PY" -s "$CODE/scripts/train.py" \
    --manifest "$MANIFEST" \
    --outdir "$out" \
    --model "$model" \
    --split "$split" \
    --label-fraction "$frac" \
    --seed "$seed" \
    --img-size 128 \
    --epochs 1 \
    --patience 1 \
    --batch-size 1 \
    --num-workers 0 \
    --lr 0.001 \
    --max-train-samples 3 \
    --max-val-samples 3 \
    $bdarg
}

SEED=42

# ------------------------------------------------------------
# 3. Smoke version of full experimental plan
# ------------------------------------------------------------

echo
echo "[3] Main baselines: 3 models x 2 splits"
for model in unet aspp tinyvit; do
  for split in random region; do
    run_one "$model" "$split" 1.00 0 "$SEED"
  done
done

echo
echo "[4] Label-efficiency smoke: 2 models x 2 fractions"
for model in unet tinyvit; do
  for frac in 0.10 0.25; do
    run_one "$model" region "$frac" 0 "$SEED"
  done
done

echo
echo "[5] BandDrop ablation smoke: TinyViT x 2 splits"
for split in random region; do
  run_one tinyvit "$split" 1.00 1 "$SEED"
done

# ------------------------------------------------------------
# 4. Aggregate
# ------------------------------------------------------------
echo
echo "[6] Aggregate smoke results..."
PYTHONNOUSERSITE=1 "$PY" -s "$CODE/scripts/aggregate_results.py" \
  --runs "$RUNS" \
  --out "$RUNS/all_results.csv"

echo
echo "============================================================"
echo "SMOKE METHOD TEST DONE"
echo "============================================================"
echo "Results:"
echo "  $RUNS/all_results.csv"
echo
echo "Run folders:"
echo "  $RUNS/"
echo
echo "Preview PNG still here:"
echo "  $BASE/preview_smoke/CONTACT_SHEET.png"

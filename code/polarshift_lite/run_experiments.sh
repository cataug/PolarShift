#!/usr/bin/env bash
set -euo pipefail

export BASE="${BASE:-/home/tahiti/PolarShift}"
export CODE="$BASE/code/polarshift_lite"
export PY="$BASE/.polars_env/bin/python"
export DATA_ROOT="$BASE/raw/global_sentinel2_snow/extracted"
export RUNS="$BASE/runs_polarshift_lite"
export MANIFEST="$CODE/data/manifest.csv"

mkdir -p "$RUNS" "$CODE/data"

echo "BASE      = $BASE"
echo "CODE      = $CODE"
echo "DATA_ROOT = $DATA_ROOT"
echo "RUNS      = $RUNS"
echo "PY        = $PY"

"$PY" "$CODE/scripts/00_make_manifest.py" \
  --root "$DATA_ROOT" \
  --out "$MANIFEST" \
  --seed 42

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

  if [ -f "$out/metrics.json" ]; then
    echo "SKIP existing: $name"
    return 0
  fi

  echo
  echo "============================================================"
  echo "RUN: $name"
  echo "============================================================"

  "$PY" "$CODE/scripts/train.py" \
    --manifest "$MANIFEST" \
    --outdir "$out" \
    --model "$model" \
    --split "$split" \
    --label-fraction "$frac" \
    --seed "$seed" \
    --img-size "${IMG_SIZE:-256}" \
    --epochs "${EPOCHS:-20}" \
    --patience "${PATIENCE:-5}" \
    --batch-size "${BATCH:-16}" \
    --num-workers "${WORKERS:-4}" \
    --lr "${LR:-0.001}" \
    $bdarg
}

SEED="${SEED:-42}"

# ------------------------------------------------------------
# Block 1. Main baselines
# 3 models x 2 splits = 6 runs
# ------------------------------------------------------------
for model in unet aspp tinyvit; do
  for split in random region; do
    run_one "$model" "$split" 1.00 0 "$SEED"
  done
done

# ------------------------------------------------------------
# Block 2. Label efficiency
# 2 models x 2 extra fractions on region split = 4 new runs
# 100% already covered above.
# ------------------------------------------------------------
for model in unet tinyvit; do
  for frac in 0.10 0.25; do
    run_one "$model" region "$frac" 0 "$SEED"
  done
done

# ------------------------------------------------------------
# Block 3. BandDrop ablation
# best/foundation-like model x 2 splits = 2 runs
# ------------------------------------------------------------
for split in random region; do
  run_one tinyvit "$split" 1.00 1 "$SEED"
done

# ------------------------------------------------------------
# Aggregate
# ------------------------------------------------------------
"$PY" "$CODE/scripts/aggregate_results.py" \
  --runs "$RUNS" \
  --out "$RUNS/all_results.csv"

echo
echo "DONE."
echo "Results:"
echo "  $RUNS/all_results.csv"

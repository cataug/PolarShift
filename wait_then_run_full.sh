#!/usr/bin/env bash
set -euo pipefail

export BASE=/home/tahiti/PolarShift
export CODE=$BASE/code/polarshift_lite
export PY=$BASE/.polars_env/bin/python
export LOGDIR=$BASE/logs/polarshift_wait_full
mkdir -p "$LOGDIR"

echo "BASE=$BASE"
echo "CODE=$CODE"
echo "PY=$PY"
echo "LOGDIR=$LOGDIR"

# Create env if missing
if [ ! -x "$PY" ]; then
  echo "[ENV] .polars_env missing, creating..."
  BASE="$BASE" PYTHONNOUSERSITE=1 bash "$CODE/setup_env.sh"
fi

echo "[CHECK] Python env"
PYTHONNOUSERSITE=1 "$PY" -s - <<'PY'
import sys, torch, numpy
print("PYTHON:", sys.executable)
print("TORCH :", torch.__version__, "cuda:", torch.cuda.is_available())
print("NUMPY :", numpy.__version__, numpy.__file__)
PY

echo "[START] Waiting for GPU, then running full PolarShift plan..."

PYTHONNOUSERSITE=1 "$PY" -s "$CODE/dynamic_gpu_scheduler.py" \
  --base "$BASE" \
  --max-parallel 1 \
  --min-free-mb 30000 \
  --max-util 10 \
  --poll-sec 60 \
  --epochs 20 \
  --patience 5 \
  --batch 16 \
  --workers 4 \
  --img-size 256 \
  2>&1 | tee "$LOGDIR/wait_then_run_full.log"

echo "[DONE] Full run finished."

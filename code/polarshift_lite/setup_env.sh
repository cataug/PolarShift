#!/usr/bin/env bash
set -euo pipefail

export BASE="${BASE:-/home/tahiti/PolarShift}"
export VENV="$BASE/.polars_env"
export PY="$VENV/bin/python"

echo "Creating isolated PolarShift env: $VENV"

if [ ! -x "$PY" ]; then
  python3 -m venv "$VENV"
fi

"$PY" -m pip install -q --upgrade pip setuptools wheel

# Keep this env clean. No rasterio.
"$PY" -m pip uninstall -y rasterio >/dev/null 2>&1 || true

# Pinned versions to avoid the tifffile/numpy mess.
"$PY" -m pip install -q --force-reinstall --no-cache-dir \
  numpy==1.26.4 \
  tifffile==2024.8.30 \
  imagecodecs==2024.9.22 \
  pillow==10.4.0 \
  matplotlib==3.8.4 \
  tqdm==4.66.5

# Install torch if missing.
if ! "$PY" - <<'PY'
try:
    import torch
    print("torch exists:", torch.__version__)
except Exception:
    raise SystemExit(1)
PY
then
  echo "Installing PyTorch CUDA wheel..."
  "$PY" -m pip install -q torch torchvision --index-url https://download.pytorch.org/whl/cu121
fi

"$PY" - <<'PY'
import sys
import numpy as np
import torch
import tifffile
print("PYTHON:", sys.executable)
print("numpy:", np.__version__)
print("torch:", torch.__version__)
print("cuda available:", torch.cuda.is_available())
print("tifffile:", tifffile.__version__)
PY

echo "DONE env."

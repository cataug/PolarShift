#!/usr/bin/env bash
set -euo pipefail

BASE=/home/tahiti/PolarShift
DATA_ROOT=$BASE/raw/global_sentinel2_snow/extracted
OUT=$BASE/preview_smoke
VENV=$BASE/.smoke_env
PY=$VENV/bin/python

mkdir -p "$OUT"

echo "DATA_ROOT=$DATA_ROOT"
echo "OUT=$OUT"

if [ ! -d "$DATA_ROOT/raw" ]; then
  echo "ERROR: no raw dir: $DATA_ROOT/raw"
  exit 1
fi

if [ ! -d "$DATA_ROOT/snow_labels" ]; then
  echo "ERROR: no mask dir: $DATA_ROOT/snow_labels"
  exit 1
fi

echo "Creating clean smoke env..."
rm -rf "$VENV"
python3 -m venv "$VENV"

echo "Installing deps..."
PYTHONNOUSERSITE=1 "$PY" -s -m pip install -q --upgrade pip
PYTHONNOUSERSITE=1 "$PY" -s -m pip install -q --no-cache-dir \
  numpy==1.26.4 \
  tifffile==2024.8.30 \
  imagecodecs==2024.9.22 \
  pillow==10.4.0

echo "Checking imports..."
PYTHONNOUSERSITE=1 "$PY" -s - <<'PY'
import sys, numpy, tifffile
print("PYTHON:", sys.executable)
print("NUMPY :", numpy.__version__, numpy.__file__)
print("TIFF  :", tifffile.__version__, tifffile.__file__)
PY

cat > "$OUT/make_smoke_preview.py" <<'PY'
from pathlib import Path
import random
import numpy as np
import tifffile
from PIL import Image, ImageDraw

ROOT = Path("/home/tahiti/PolarShift/raw/global_sentinel2_snow/extracted")
RAW = ROOT / "raw"
MASKS = ROOT / "snow_labels"
OUT = Path("/home/tahiti/PolarShift/preview_smoke")
OUT.mkdir(parents=True, exist_ok=True)

def read_tif(path):
    return np.asarray(tifffile.imread(str(path)))

def to_chw(arr):
    arr = np.asarray(arr)
    arr = np.squeeze(arr)

    if arr.ndim == 2:
        return arr[None, :, :]

    if arr.ndim == 3:
        # C,H,W
        if arr.shape[0] <= 20 and arr.shape[1] > 20 and arr.shape[2] > 20:
            return arr
        # H,W,C
        if arr.shape[-1] <= 20:
            return np.transpose(arr, (2, 0, 1))

    raise RuntimeError(f"Bad image shape: {arr.shape}")

def stretch(x):
    x = x.astype(np.float32)
    lo, hi = np.nanpercentile(x, [2, 98])
    if not np.isfinite(lo) or not np.isfinite(hi) or hi <= lo:
        return np.zeros_like(x, dtype=np.uint8)
    y = np.clip((x - lo) / (hi - lo), 0, 1)
    return (255 * y).astype(np.uint8)

def make_rgb(img):
    img = to_chw(img)
    c, h, w = img.shape

    # Sentinel-2 RGB: B04/B03/B02 = indices 3/2/1
    if c >= 4:
        r, g, b = img[3], img[2], img[1]
    elif c >= 3:
        r, g, b = img[0], img[1], img[2]
    else:
        r = g = b = img[0]

    rgb = np.stack([stretch(r), stretch(g), stretch(b)], axis=-1)
    return Image.fromarray(rgb, "RGB")

def make_mask(mask):
    m = np.asarray(mask)
    m = np.squeeze(m)

    if m.ndim == 3:
        if m.shape[0] <= 5:
            m = m[0]
        else:
            m = m[:, :, 0]

    m = (m > 0).astype(np.uint8) * 255
    return Image.fromarray(m, "L")

def make_overlay(rgb, mask):
    rgb = rgb.convert("RGBA")
    mask = mask.convert("L")
    blue = Image.new("RGBA", rgb.size, (0, 100, 255, 0))
    blue.putalpha(mask.point(lambda v: int(v * 0.45)))
    return Image.alpha_composite(rgb, blue).convert("RGB")

pairs = []
for img in sorted(RAW.glob("*_sentinel.tif")):
    key = img.name.replace("_sentinel.tif", "")
    mask = MASKS / f"{key}_snow_mask.tif"
    if mask.exists():
        pairs.append((key, img, mask))

print("pairs:", len(pairs))
if not pairs:
    raise RuntimeError("No pairs found")

random.seed(42)
samples = random.sample(pairs, 3)

tiles = []
for i, (key, img_path, mask_path) in enumerate(samples):
    print()
    print("PAIR:", key)
    print("IMG :", img_path)
    print("MASK:", mask_path)

    img = read_tif(img_path)
    mask = read_tif(mask_path)

    print("img shape:", img.shape, img.dtype, "min/max:", np.nanmin(img), np.nanmax(img))
    print("mask shape:", mask.shape, mask.dtype, "unique:", np.unique(mask)[:20])

    rgb = make_rgb(img).resize((256, 256), Image.Resampling.NEAREST)
    m = make_mask(mask).resize((256, 256), Image.Resampling.NEAREST)
    ov = make_overlay(rgb, m)

    rgb.save(OUT / f"{i:02d}_{key}_rgb.png")
    m.save(OUT / f"{i:02d}_{key}_mask.png")
    ov.save(OUT / f"{i:02d}_{key}_overlay.png")

    tiles.append((key, rgb, m.convert("RGB"), ov))

cell_w, cell_h = 280, 315
sheet = Image.new("RGB", (3 * cell_w, len(tiles) * cell_h), "white")
draw = ImageDraw.Draw(sheet)

for r, (key, rgb, m, ov) in enumerate(tiles):
    y0 = r * cell_h
    draw.text((8, y0 + 5), key[:55], fill=(0, 0, 0))
    for c, (title, im) in enumerate([("RGB", rgb), ("MASK", m), ("OVERLAY", ov)]):
        x0 = c * cell_w
        draw.text((x0 + 8, y0 + 25), title, fill=(0, 0, 0))
        sheet.paste(im, (x0 + 8, y0 + 50))

out_path = OUT / "CONTACT_SHEET.png"
sheet.save(out_path)
print()
print("SAVED:", out_path)
PY

echo "Running smoke preview..."
PYTHONNOUSERSITE=1 "$PY" -s "$OUT/make_smoke_preview.py"

echo
echo "DONE. Open this file:"
echo "$OUT/CONTACT_SHEET.png"

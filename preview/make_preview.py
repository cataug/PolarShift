
from pathlib import Path
from collections import defaultdict
import re
import random
import subprocess
import sys

# install/read deps inside separate process only
try:
    import rasterio
except Exception:
    subprocess.check_call([sys.executable, "-m", "pip", "install", "-q", "rasterio"])
    import rasterio

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path("/home/tahiti/PolarShift/raw/global_sentinel2_snow/extracted")
OUT_PNG = Path("/home/tahiti/PolarShift/preview/snow_dataset_preview.png")

raw_dir = ROOT / "raw"
mask_dir = ROOT / "snow_labels"

img_files = sorted(raw_dir.glob("*.tif"))
mask_files = sorted(mask_dir.glob("*.tif"))

def key_from_name(path):
    s = path.stem.lower()
    s = s.replace("_sentinel", "")
    s = s.replace("_snow_mask", "")
    s = s.replace("_mask", "")
    return s

imgs = {key_from_name(p): p for p in img_files}
masks = {key_from_name(p): p for p in mask_files}
keys = sorted(set(imgs) & set(masks))

print("ROOT:", ROOT)
print("images:", len(img_files))
print("masks:", len(mask_files))
print("pairs:", len(keys))

if len(keys) == 0:
    raise RuntimeError("No pairs found")

def read_raster(path):
    with rasterio.open(path) as src:
        arr = src.read()
    return arr

def stretch(x):
    x = np.asarray(x).astype(np.float32)
    lo, hi = np.nanpercentile(x, [2, 98])
    if hi <= lo:
        return np.zeros_like(x, dtype=np.float32)
    return np.clip((x - lo) / (hi - lo), 0, 1)

def make_rgb(arr):
    arr = np.asarray(arr)

    # rasterio: C,H,W
    if arr.ndim == 3:
        c, h, w = arr.shape

        # Sentinel-2 assumed order:
        # B01,B02,B03,B04,... => RGB = B04,B03,B02
        if c >= 4:
            rgb = np.stack([arr[3], arr[2], arr[1]], axis=-1)
            return stretch(rgb)

        if c >= 3:
            rgb = np.stack([arr[0], arr[1], arr[2]], axis=-1)
            return stretch(rgb)

        return stretch(arr[0])

    return stretch(arr)

def make_mask(arr):
    arr = np.asarray(arr)
    arr = np.squeeze(arr)
    if arr.ndim == 3:
        arr = arr[0]
    return arr

random.seed(42)
samples = random.sample(keys, min(8, len(keys)))

fig, axes = plt.subplots(len(samples), 3, figsize=(15, 4 * len(samples)))

if len(samples) == 1:
    axes = np.array([axes])

for row, k in enumerate(samples):
    img_path = imgs[k]
    mask_path = masks[k]

    img = read_raster(img_path)
    mask = read_raster(mask_path)

    rgb = make_rgb(img)
    m = make_mask(mask)

    print()
    print("PAIR:", k)
    print("image:", img_path.relative_to(ROOT), "shape:", img.shape, "dtype:", img.dtype)
    print("mask :", mask_path.relative_to(ROOT), "shape:", mask.shape, "dtype:", mask.dtype)
    print("mask unique:", np.unique(m)[:20])

    axes[row, 0].imshow(rgb)
    axes[row, 0].set_title("Sentinel-2 RGB\n" + k, fontsize=9)
    axes[row, 0].axis("off")

    axes[row, 1].imshow(m, cmap="gray")
    axes[row, 1].set_title("Snow mask", fontsize=9)
    axes[row, 1].axis("off")

    axes[row, 2].imshow(rgb)
    axes[row, 2].imshow(m, cmap="Blues", alpha=0.35)
    axes[row, 2].set_title("Overlay", fontsize=9)
    axes[row, 2].axis("off")

plt.tight_layout()
OUT_PNG.parent.mkdir(parents=True, exist_ok=True)
plt.savefig(OUT_PNG, dpi=150, bbox_inches="tight")
print()
print("SAVED:", OUT_PNG)

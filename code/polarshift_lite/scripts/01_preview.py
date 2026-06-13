#!/usr/bin/env python3
import argparse
import random
from pathlib import Path

import numpy as np
import tifffile
import warnings
import logging

warnings.filterwarnings("ignore", message=".*GDAL_NODATA.*")
warnings.filterwarnings("ignore", category=UserWarning, module="tifffile")
logging.getLogger("tifffile").setLevel(logging.ERROR)
from PIL import Image, ImageDraw

def read_tif(path):
    return np.asarray(tifffile.imread(str(path)))

def as_chw(arr):
    arr = np.asarray(arr)
    arr = np.squeeze(arr)
    if arr.ndim == 2:
        arr = arr[None, ...]
    if arr.ndim == 3 and arr.shape[-1] <= 32 and arr.shape[0] > 32:
        arr = np.transpose(arr, (2,0,1))
    return arr

def stretch(x):
    x = x.astype(np.float32)
    lo, hi = np.nanpercentile(x, [2, 98])
    if hi <= lo:
        return np.zeros_like(x, dtype=np.uint8)
    y = np.clip((x - lo) / (hi - lo), 0, 1)
    return (y * 255).astype(np.uint8)

def rgb_from_s2(arr):
    arr = as_chw(arr)
    if arr.shape[0] >= 4:
        rgb = np.stack([stretch(arr[3]), stretch(arr[2]), stretch(arr[1])], axis=-1)
    elif arr.shape[0] >= 3:
        rgb = np.stack([stretch(arr[0]), stretch(arr[1]), stretch(arr[2])], axis=-1)
    else:
        g = stretch(arr[0])
        rgb = np.stack([g,g,g], axis=-1)
    return Image.fromarray(rgb, "RGB")

def mask_img(arr):
    m = np.squeeze(arr)
    if m.ndim == 3:
        m = m[0]
    if m.max() <= 1:
        m = (m > 0).astype(np.uint8) * 255
    else:
        m = stretch(m)
    return Image.fromarray(m.astype(np.uint8), "L")

def overlay(rgb, mask):
    rgb = rgb.convert("RGBA")
    mask = mask.convert("L")
    blue = Image.new("RGBA", rgb.size, (0, 90, 255, 0))
    blue.putalpha(mask.point(lambda v: int(v * 0.45)))
    return Image.alpha_composite(rgb, blue).convert("RGB")

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--n", type=int, default=8)
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    root = Path(args.root)
    raw = root / "raw"
    masks = root / "snow_labels"
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    pairs = []
    for img in sorted(raw.glob("*_sentinel.tif")):
        key = img.name.replace("_sentinel.tif", "")
        mask = masks / f"{key}_snow_mask.tif"
        if mask.exists():
            pairs.append((key, img, mask))

    print("Pairs:", len(pairs))
    random.seed(args.seed)
    samples = random.sample(pairs, min(args.n, len(pairs)))

    tiles = []
    for i, (key, img_path, mask_path) in enumerate(samples):
        img = read_tif(img_path)
        mask = read_tif(mask_path)

        print(key, "img", img.shape, img.dtype, "mask", mask.shape, mask.dtype, "unique", np.unique(mask)[:10])

        rgb = rgb_from_s2(img).resize((256, 256), Image.Resampling.NEAREST)
        m = mask_img(mask).resize((256, 256), Image.Resampling.NEAREST)
        ov = overlay(rgb, m)

        rgb.save(out / f"{i:02d}_{key}_rgb.png")
        m.save(out / f"{i:02d}_{key}_mask.png")
        ov.save(out / f"{i:02d}_{key}_overlay.png")

        tiles.append((key, rgb, m.convert("RGB"), ov))

    cell_w, cell_h = 280, 310
    sheet = Image.new("RGB", (3*cell_w, len(tiles)*cell_h), "white")
    draw = ImageDraw.Draw(sheet)

    for r, (key, rgb, m, ov) in enumerate(tiles):
        y0 = r * cell_h
        draw.text((8, y0+5), key[:45], fill=(0,0,0))
        for c, (title, im) in enumerate([("RGB", rgb), ("Mask", m), ("Overlay", ov)]):
            x0 = c * cell_w
            draw.text((x0+8, y0+22), title, fill=(0,0,0))
            sheet.paste(im, (x0+8, y0+48))

    sheet_path = out / "CONTACT_SHEET.png"
    sheet.save(sheet_path)
    print("Saved:", sheet_path)

if __name__ == "__main__":
    main()

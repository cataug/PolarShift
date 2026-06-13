
from pathlib import Path
import random
import numpy as np
import tifffile
from PIL import Image, ImageEnhance

ROOT = Path("/home/tahiti/PolarShift/raw/global_sentinel2_snow/extracted")
RAW = ROOT / "raw"
MASKS = ROOT / "snow_labels"
OUT = Path("/home/tahiti/PolarShift/preview_final")
OUT.mkdir(parents=True, exist_ok=True)

img_files = sorted(RAW.glob("*_sentinel.tif"))

pairs = []
for img in img_files:
    key = img.name.replace("_sentinel.tif", "")
    mask = MASKS / f"{key}_snow_mask.tif"
    if mask.exists():
        pairs.append((key, img, mask))

print("images:", len(img_files))
print("pairs :", len(pairs))

if not pairs:
    raise RuntimeError("No image-mask pairs found")

def read_tif(path):
    return np.asarray(tifffile.imread(str(path)))

def as_chw(arr):
    arr = np.asarray(arr)
    arr = np.squeeze(arr)

    # If H,W,C with channels <= 20 -> C,H,W
    if arr.ndim == 3 and arr.shape[-1] <= 20:
        arr = np.transpose(arr, (2, 0, 1))

    # If H,W -> 1,H,W
    if arr.ndim == 2:
        arr = arr[None, ...]

    return arr

def robust_stretch(x, p1=2, p2=98):
    x = x.astype(np.float32)
    lo, hi = np.nanpercentile(x, [p1, p2])
    if not np.isfinite(lo) or not np.isfinite(hi) or hi <= lo:
        return np.zeros_like(x, dtype=np.uint8)
    y = (x - lo) / (hi - lo)
    y = np.clip(y, 0, 1)
    return (y * 255).astype(np.uint8)

def make_rgb(img):
    img = as_chw(img)
    c, h, w = img.shape

    # Sentinel-2 expected:
    # B01,B02,B03,B04,... => RGB = B04,B03,B02 = 3,2,1 zero-based
    if c >= 4:
        r = img[3]
        g = img[2]
        b = img[1]
    elif c >= 3:
        r = img[0]
        g = img[1]
        b = img[2]
    else:
        r = g = b = img[0]

    rgb = np.stack([
        robust_stretch(r),
        robust_stretch(g),
        robust_stretch(b)
    ], axis=-1)

    return Image.fromarray(rgb, mode="RGB")

def make_mask(mask):
    m = np.asarray(mask)
    m = np.squeeze(m)

    if m.ndim == 3:
        m = m[0]

    # handle 0/1, 0/255, or arbitrary labels
    vals = np.unique(m)
    if m.max() <= 1:
        m8 = (m.astype(np.uint8) * 255)
    else:
        m8 = robust_stretch(m)

    return Image.fromarray(m8.astype(np.uint8), mode="L")

def make_overlay(rgb, mask):
    rgb = rgb.convert("RGBA")
    mask = mask.convert("L")

    blue = Image.new("RGBA", rgb.size, (0, 90, 255, 0))
    alpha = mask.point(lambda v: int(v * 0.45))
    blue.putalpha(alpha)

    return Image.alpha_composite(rgb, blue).convert("RGB")

random.seed(42)
samples = random.sample(pairs, min(8, len(pairs)))

saved = []

for i, (key, img_path, mask_path) in enumerate(samples):
    print()
    print("PAIR:", key)
    print(" image:", img_path)
    print(" mask :", mask_path)

    img = read_tif(img_path)
    mask = read_tif(mask_path)

    print(" image shape:", img.shape, "dtype:", img.dtype, "min/max:", np.nanmin(img), np.nanmax(img))
    print(" mask  shape:", mask.shape, "dtype:", mask.dtype, "unique:", np.unique(mask)[:20])

    rgb = make_rgb(img)
    mask_img = make_mask(mask)
    overlay = make_overlay(rgb, mask_img)

    # enlarge if tiny
    scale = 3
    new_size = (rgb.width * scale, rgb.height * scale)
    rgb = rgb.resize(new_size, Image.Resampling.NEAREST)
    mask_img = mask_img.resize(new_size, Image.Resampling.NEAREST)
    overlay = overlay.resize(new_size, Image.Resampling.NEAREST)

    rgb_path = OUT / f"{i:02d}_{key}_rgb.png"
    mask_path_out = OUT / f"{i:02d}_{key}_mask.png"
    overlay_path = OUT / f"{i:02d}_{key}_overlay.png"

    rgb.save(rgb_path)
    mask_img.save(mask_path_out)
    overlay.save(overlay_path)

    saved.append((key, rgb_path, mask_path_out, overlay_path))

# make contact sheet
thumb_w, thumb_h = saved[0][1].open if False else (0, 0)

cols = 3
rows = len(saved)
cell_w = 420
cell_h = 420
label_h = 34

sheet = Image.new("RGB", (cols * cell_w, rows * (cell_h + label_h)), "white")

from PIL import ImageDraw
draw = ImageDraw.Draw(sheet)

for r, (key, rgb_path, mask_path_out, overlay_path) in enumerate(saved):
    for c, path in enumerate([rgb_path, mask_path_out, overlay_path]):
        im = Image.open(path).convert("RGB")
        im.thumbnail((cell_w - 12, cell_h - 12), Image.Resampling.LANCZOS)

        x = c * cell_w + (cell_w - im.width) // 2
        y = r * (cell_h + label_h) + label_h + (cell_h - im.height) // 2

        sheet.paste(im, (x, y))

    ytxt = r * (cell_h + label_h) + 5
    draw.text((8, ytxt), key, fill=(0, 0, 0))
    draw.text((cell_w + 8, ytxt), "snow mask", fill=(0, 0, 0))
    draw.text((2 * cell_w + 8, ytxt), "overlay", fill=(0, 0, 0))

sheet_path = OUT / "CONTACT_SHEET.png"
sheet.save(sheet_path)

print()
print("SAVED CONTACT SHEET:", sheet_path)
print("SAVED FILES:")
for item in saved:
    print(item)

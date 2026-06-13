#!/usr/bin/env bash
set -euo pipefail

export BASE="${BASE:-/home/tahiti/PolarShift}"
export CODE="$BASE/code/polarshift_lite"
export DATA_ROOT="$BASE/raw/global_sentinel2_snow/extracted"
export RUNS="$BASE/runs_polarshift_lite"
export LOGS="$BASE/logs"

mkdir -p "$CODE/scripts" "$CODE/data" "$CODE/splits" "$RUNS" "$LOGS"

echo "BASE      = $BASE"
echo "CODE      = $CODE"
echo "DATA_ROOT = $DATA_ROOT"
echo "RUNS      = $RUNS"

# ============================================================
# setup_env.sh
# ============================================================

cat > "$CODE/setup_env.sh" <<'EOF'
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
EOF

chmod +x "$CODE/setup_env.sh"

# ============================================================
# 00_make_manifest.py
# ============================================================

cat > "$CODE/scripts/00_make_manifest.py" <<'PY'
#!/usr/bin/env python3
import argparse
import csv
import random
import re
from pathlib import Path
from collections import Counter, defaultdict

REGION_TEST = {"arctic_urban", "snow_high_lat"}
REGION_VAL = {"alpine_asia"}

def parse_region(key: str) -> str:
    # key example: tile_04081_arctic_urban_04082
    m = re.match(r"tile_\d+_(.+)_\d+$", key)
    if not m:
        return "unknown"
    return m.group(1)

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    root = Path(args.root)
    raw = root / "raw"
    masks = root / "snow_labels"
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)

    imgs = sorted(raw.glob("*_sentinel.tif"))
    rows = []

    for img in imgs:
        key = img.name.replace("_sentinel.tif", "")
        mask = masks / f"{key}_snow_mask.tif"
        if not mask.exists():
            continue
        region = parse_region(key)
        rows.append({
            "key": key,
            "image": str(img),
            "mask": str(mask),
            "region": region,
        })

    if not rows:
        raise RuntimeError(f"No pairs found under {root}")

    # random split, stratified by region
    rng = random.Random(args.seed)
    by_region = defaultdict(list)
    for r in rows:
        by_region[r["region"]].append(r)

    for region, items in by_region.items():
        rng.shuffle(items)
        n = len(items)
        n_train = int(0.70 * n)
        n_val = int(0.15 * n)
        for i, item in enumerate(items):
            if i < n_train:
                item["split_random"] = "train"
            elif i < n_train + n_val:
                item["split_random"] = "val"
            else:
                item["split_random"] = "test"

    # region-held-out split
    for r in rows:
        if r["region"] in REGION_TEST:
            r["split_region"] = "test"
        elif r["region"] in REGION_VAL:
            r["split_region"] = "val"
        else:
            r["split_region"] = "train"

    cols = ["key", "image", "mask", "region", "split_random", "split_region"]
    with out.open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=cols)
        w.writeheader()
        w.writerows(rows)

    print("Saved:", out)
    print("Total pairs:", len(rows))
    print("Regions:")
    for k, v in Counter(r["region"] for r in rows).most_common():
        print(f"  {k:20s} {v}")

    print("\nRandom split:")
    print(Counter(r["split_random"] for r in rows))

    print("\nRegion split:")
    print(Counter(r["split_region"] for r in rows))
    print("Region-test:", sorted(REGION_TEST))
    print("Region-val :", sorted(REGION_VAL))

if __name__ == "__main__":
    main()
PY

chmod +x "$CODE/scripts/00_make_manifest.py"

# ============================================================
# train.py
# ============================================================

cat > "$CODE/scripts/train.py" <<'PY'
#!/usr/bin/env python3
import argparse
import csv
import json
import math
import os
import random
import time
from pathlib import Path
from collections import defaultdict

import numpy as np
import tifffile
from tqdm import tqdm

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader


# -----------------------------
# Reproducibility
# -----------------------------

def set_seed(seed: int):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


# -----------------------------
# Data utilities
# -----------------------------

S2_CHANNELS = 13

# Sentinel-2 assumed order:
# 0 B01
# 1 B02 blue
# 2 B03 green
# 3 B04 red
# 4 B05 red-edge
# 5 B06 red-edge
# 6 B07 red-edge
# 7 B08 NIR
# 8 B8A narrow NIR
# 9 B09 water vapor
# 10 B11 SWIR
# 11 B12 SWIR
# 12 optional/extra

BAND_GROUPS = {
    "visible": [1, 2, 3],
    "rededge": [4, 5, 6],
    "nir": [7, 8],
    "swir": [10, 11],
}

SCENARIOS = ["full", "rgb_only", "no_nir", "no_swir"]


def read_tif(path: str) -> np.ndarray:
    arr = tifffile.imread(path)
    return np.asarray(arr)


def as_chw(arr: np.ndarray) -> np.ndarray:
    arr = np.asarray(arr)
    arr = np.squeeze(arr)

    if arr.ndim == 2:
        arr = arr[None, ...]

    # H,W,C -> C,H,W
    if arr.ndim == 3 and arr.shape[-1] <= 32 and arr.shape[0] > 32:
        arr = np.transpose(arr, (2, 0, 1))

    if arr.ndim != 3:
        raise ValueError(f"Unexpected image shape: {arr.shape}")

    c, h, w = arr.shape

    if c < S2_CHANNELS:
        pad = np.zeros((S2_CHANNELS - c, h, w), dtype=arr.dtype)
        arr = np.concatenate([arr, pad], axis=0)
    elif c > S2_CHANNELS:
        arr = arr[:S2_CHANNELS]

    return arr


def normalize_s2(arr: np.ndarray) -> np.ndarray:
    arr = arr.astype(np.float32)
    arr = np.nan_to_num(arr, nan=0.0, posinf=0.0, neginf=0.0)

    # Sentinel-like reflectance. Works for 0..10000 uint16.
    arr = np.clip(arr, 0, 10000) / 10000.0
    return arr


def apply_scenario(x: torch.Tensor, scenario: str) -> torch.Tensor:
    # x: C,H,W
    if scenario == "full":
        return x

    y = x.clone()

    if scenario == "rgb_only":
        keep = set(BAND_GROUPS["visible"])
        for c in range(y.shape[0]):
            if c not in keep:
                y[c].zero_()
        return y

    if scenario == "no_nir":
        for c in BAND_GROUPS["nir"]:
            if c < y.shape[0]:
                y[c].zero_()
        return y

    if scenario == "no_swir":
        for c in BAND_GROUPS["swir"]:
            if c < y.shape[0]:
                y[c].zero_()
        return y

    raise ValueError(f"Unknown scenario: {scenario}")


def apply_banddrop(x: torch.Tensor, p: float = 0.30) -> torch.Tensor:
    y = x.clone()
    dropped_any = False

    for _, idxs in BAND_GROUPS.items():
        if random.random() < p:
            for c in idxs:
                if c < y.shape[0]:
                    y[c].zero_()
            dropped_any = True

    # Avoid fully useless input.
    if y.abs().sum() == 0:
        return x

    return y if dropped_any else x


class SnowDataset(Dataset):
    def __init__(
        self,
        rows,
        img_size=256,
        scenario="full",
        train=False,
        banddrop=False,
    ):
        self.rows = rows
        self.img_size = img_size
        self.scenario = scenario
        self.train = train
        self.banddrop = banddrop

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, idx):
        r = self.rows[idx]

        img = read_tif(r["image"])
        mask = read_tif(r["mask"])

        img = as_chw(img)
        img = normalize_s2(img)

        mask = np.asarray(mask)
        mask = np.squeeze(mask)
        if mask.ndim == 3:
            mask = mask[0]

        mask = (mask > 0).astype(np.float32)

        x = torch.from_numpy(img).float()
        y = torch.from_numpy(mask[None, ...]).float()

        # resize to fixed size
        if x.shape[-1] != self.img_size or x.shape[-2] != self.img_size:
            x = F.interpolate(
                x[None, ...],
                size=(self.img_size, self.img_size),
                mode="bilinear",
                align_corners=False,
            )[0]
            y = F.interpolate(
                y[None, ...],
                size=(self.img_size, self.img_size),
                mode="nearest",
            )[0]

        # Simple spatial augmentations
        if self.train:
            if random.random() < 0.5:
                x = torch.flip(x, dims=[2])
                y = torch.flip(y, dims=[2])
            if random.random() < 0.5:
                x = torch.flip(x, dims=[1])
                y = torch.flip(y, dims=[1])
            k = random.randint(0, 3)
            if k:
                x = torch.rot90(x, k, dims=[1, 2])
                y = torch.rot90(y, k, dims=[1, 2])

            if self.banddrop:
                x = apply_banddrop(x, p=0.30)

        x = apply_scenario(x, self.scenario)

        return {
            "x": x.contiguous(),
            "y": y.contiguous(),
            "key": r["key"],
            "region": r["region"],
        }


def load_manifest(path: str):
    with open(path, newline="") as f:
        return list(csv.DictReader(f))


def select_split(rows, split_name: str, split_value: str):
    col = f"split_{split_name}"
    return [r for r in rows if r[col] == split_value]


def label_fraction_subset(rows, fraction: float, seed: int):
    if fraction >= 0.999:
        return rows

    rng = random.Random(seed)
    by_region = defaultdict(list)
    for r in rows:
        by_region[r["region"]].append(r)

    selected = []
    for region, items in by_region.items():
        items = list(items)
        rng.shuffle(items)
        k = max(1, int(round(len(items) * fraction)))
        selected.extend(items[:k])

    rng.shuffle(selected)
    return selected


# -----------------------------
# Models
# -----------------------------

class ConvBNAct(nn.Module):
    def __init__(self, c1, c2, k=3, s=1, p=None):
        super().__init__()
        if p is None:
            p = k // 2
        self.net = nn.Sequential(
            nn.Conv2d(c1, c2, k, s, p, bias=False),
            nn.BatchNorm2d(c2),
            nn.SiLU(inplace=True),
        )

    def forward(self, x):
        return self.net(x)


class UNetSmall(nn.Module):
    def __init__(self, in_ch=13, base=32):
        super().__init__()
        self.e1 = nn.Sequential(ConvBNAct(in_ch, base), ConvBNAct(base, base))
        self.e2 = nn.Sequential(ConvBNAct(base, base*2, s=2), ConvBNAct(base*2, base*2))
        self.e3 = nn.Sequential(ConvBNAct(base*2, base*4, s=2), ConvBNAct(base*4, base*4))
        self.e4 = nn.Sequential(ConvBNAct(base*4, base*8, s=2), ConvBNAct(base*8, base*8))

        self.d3 = nn.Sequential(ConvBNAct(base*8 + base*4, base*4), ConvBNAct(base*4, base*4))
        self.d2 = nn.Sequential(ConvBNAct(base*4 + base*2, base*2), ConvBNAct(base*2, base*2))
        self.d1 = nn.Sequential(ConvBNAct(base*2 + base, base), ConvBNAct(base, base))
        self.out = nn.Conv2d(base, 1, 1)

    def forward(self, x):
        e1 = self.e1(x)
        e2 = self.e2(e1)
        e3 = self.e3(e2)
        e4 = self.e4(e3)

        d3 = F.interpolate(e4, size=e3.shape[-2:], mode="bilinear", align_corners=False)
        d3 = self.d3(torch.cat([d3, e3], dim=1))

        d2 = F.interpolate(d3, size=e2.shape[-2:], mode="bilinear", align_corners=False)
        d2 = self.d2(torch.cat([d2, e2], dim=1))

        d1 = F.interpolate(d2, size=e1.shape[-2:], mode="bilinear", align_corners=False)
        d1 = self.d1(torch.cat([d1, e1], dim=1))

        return self.out(d1)


class ASPP(nn.Module):
    def __init__(self, c, out):
        super().__init__()
        self.b1 = ConvBNAct(c, out, k=1, p=0)
        self.b2 = nn.Sequential(nn.Conv2d(c, out, 3, padding=2, dilation=2, bias=False), nn.BatchNorm2d(out), nn.SiLU(inplace=True))
        self.b3 = nn.Sequential(nn.Conv2d(c, out, 3, padding=4, dilation=4, bias=False), nn.BatchNorm2d(out), nn.SiLU(inplace=True))
        self.b4 = nn.Sequential(nn.Conv2d(c, out, 3, padding=8, dilation=8, bias=False), nn.BatchNorm2d(out), nn.SiLU(inplace=True))
        self.proj = ConvBNAct(out*4, out, k=1, p=0)

    def forward(self, x):
        return self.proj(torch.cat([self.b1(x), self.b2(x), self.b3(x), self.b4(x)], dim=1))


class ASPPNet(nn.Module):
    def __init__(self, in_ch=13, base=32):
        super().__init__()
        self.stem = nn.Sequential(ConvBNAct(in_ch, base), ConvBNAct(base, base))
        self.e2 = nn.Sequential(ConvBNAct(base, base*2, s=2), ConvBNAct(base*2, base*2))
        self.e3 = nn.Sequential(ConvBNAct(base*2, base*4, s=2), ConvBNAct(base*4, base*4))
        self.e4 = nn.Sequential(ConvBNAct(base*4, base*8, s=2), ConvBNAct(base*8, base*8))
        self.aspp = ASPP(base*8, base*4)
        self.dec = nn.Sequential(
            ConvBNAct(base*4 + base*2, base*2),
            ConvBNAct(base*2, base),
            nn.Conv2d(base, 1, 1),
        )

    def forward(self, x):
        h, w = x.shape[-2:]
        s1 = self.stem(x)
        s2 = self.e2(s1)
        s3 = self.e3(s2)
        s4 = self.e4(s3)
        z = self.aspp(s4)
        z = F.interpolate(z, size=s2.shape[-2:], mode="bilinear", align_corners=False)
        z = torch.cat([z, s2], dim=1)
        z = self.dec(z)
        z = F.interpolate(z, size=(h, w), mode="bilinear", align_corners=False)
        return z


class TinyViTSeg(nn.Module):
    def __init__(self, in_ch=13, dim=128, depth=3, heads=4, patch=8):
        super().__init__()
        self.patch = patch
        self.embed = nn.Conv2d(in_ch, dim, kernel_size=patch, stride=patch)
        enc_layer = nn.TransformerEncoderLayer(
            d_model=dim,
            nhead=heads,
            dim_feedforward=dim*4,
            dropout=0.1,
            activation="gelu",
            batch_first=True,
            norm_first=True,
        )
        self.encoder = nn.TransformerEncoder(enc_layer, num_layers=depth)
        self.decoder = nn.Sequential(
            ConvBNAct(dim, dim),
            ConvBNAct(dim, dim//2),
            nn.Conv2d(dim//2, 1, 1),
        )

    def forward(self, x):
        h, w = x.shape[-2:]
        z = self.embed(x)  # B,D,hp,wp
        b, d, hp, wp = z.shape
        tokens = z.flatten(2).transpose(1, 2)
        tokens = self.encoder(tokens)
        z = tokens.transpose(1, 2).reshape(b, d, hp, wp)
        z = self.decoder(z)
        z = F.interpolate(z, size=(h, w), mode="bilinear", align_corners=False)
        return z


def build_model(name: str, in_ch=13):
    name = name.lower()
    if name == "unet":
        return UNetSmall(in_ch=in_ch, base=32)
    if name == "aspp":
        return ASPPNet(in_ch=in_ch, base=32)
    if name == "tinyvit":
        return TinyViTSeg(in_ch=in_ch, dim=128, depth=3, heads=4, patch=8)
    raise ValueError(f"Unknown model: {name}")


# -----------------------------
# Loss and metrics
# -----------------------------

def dice_loss_with_logits(logits, target, eps=1e-6):
    probs = torch.sigmoid(logits)
    dims = (1, 2, 3)
    inter = (probs * target).sum(dims)
    denom = probs.sum(dims) + target.sum(dims)
    dice = (2 * inter + eps) / (denom + eps)
    return 1 - dice.mean()


def seg_loss(logits, target):
    bce = F.binary_cross_entropy_with_logits(logits, target)
    dl = dice_loss_with_logits(logits, target)
    return bce + dl


class MetricAccumulator:
    def __init__(self, n_bins=15):
        self.tp = 0
        self.fp = 0
        self.fn = 0
        self.tn = 0
        self.loss_sum = 0.0
        self.n_batches = 0

        self.n_bins = n_bins
        self.bin_total = np.zeros(n_bins, dtype=np.float64)
        self.bin_correct = np.zeros(n_bins, dtype=np.float64)
        self.bin_conf = np.zeros(n_bins, dtype=np.float64)

    def update(self, logits, target, loss_value=None):
        with torch.no_grad():
            probs = torch.sigmoid(logits).detach()
            pred = (probs >= 0.5).float()
            target = target.detach()

            tp = ((pred == 1) & (target == 1)).sum().item()
            fp = ((pred == 1) & (target == 0)).sum().item()
            fn = ((pred == 0) & (target == 1)).sum().item()
            tn = ((pred == 0) & (target == 0)).sum().item()

            self.tp += tp
            self.fp += fp
            self.fn += fn
            self.tn += tn

            if loss_value is not None:
                self.loss_sum += float(loss_value)
                self.n_batches += 1

            # binary ECE using confidence=max(p,1-p)
            p = probs.flatten().cpu().numpy()
            y = target.flatten().cpu().numpy()
            pred_np = (p >= 0.5).astype(np.float32)
            conf = np.maximum(p, 1 - p)
            corr = (pred_np == y).astype(np.float32)

            bins = np.minimum((conf * self.n_bins).astype(np.int64), self.n_bins - 1)
            for b in range(self.n_bins):
                m = bins == b
                if m.any():
                    self.bin_total[b] += m.sum()
                    self.bin_correct[b] += corr[m].sum()
                    self.bin_conf[b] += conf[m].sum()

    def compute(self):
        eps = 1e-8
        iou_snow = self.tp / (self.tp + self.fp + self.fn + eps)
        dice_snow = 2 * self.tp / (2 * self.tp + self.fp + self.fn + eps)

        iou_bg = self.tn / (self.tn + self.fp + self.fn + eps)
        miou = 0.5 * (iou_snow + iou_bg)

        precision = self.tp / (self.tp + self.fp + eps)
        recall = self.tp / (self.tp + self.fn + eps)
        f1_snow = 2 * precision * recall / (precision + recall + eps)
        acc = (self.tp + self.tn) / (self.tp + self.tn + self.fp + self.fn + eps)

        ece = 0.0
        total = self.bin_total.sum()
        if total > 0:
            for b in range(self.n_bins):
                if self.bin_total[b] > 0:
                    acc_b = self.bin_correct[b] / self.bin_total[b]
                    conf_b = self.bin_conf[b] / self.bin_total[b]
                    ece += (self.bin_total[b] / total) * abs(acc_b - conf_b)

        return {
            "loss": self.loss_sum / max(1, self.n_batches),
            "miou": miou,
            "iou_snow": iou_snow,
            "dice_snow": dice_snow,
            "f1_snow": f1_snow,
            "precision_snow": precision,
            "recall_snow": recall,
            "accuracy": acc,
            "ece": float(ece),
            "tp": int(self.tp),
            "fp": int(self.fp),
            "fn": int(self.fn),
            "tn": int(self.tn),
        }


def run_eval(model, loader, device):
    model.eval()
    acc = MetricAccumulator()
    with torch.no_grad():
        for batch in tqdm(loader, desc="eval", leave=False):
            x = batch["x"].to(device, non_blocking=True)
            y = batch["y"].to(device, non_blocking=True)
            logits = model(x)
            loss = seg_loss(logits, y)
            acc.update(logits, y, loss.item())
    return acc.compute()


def train_one_epoch(model, loader, optimizer, device, scaler=None):
    model.train()
    acc = MetricAccumulator()
    for batch in tqdm(loader, desc="train", leave=False):
        x = batch["x"].to(device, non_blocking=True)
        y = batch["y"].to(device, non_blocking=True)

        optimizer.zero_grad(set_to_none=True)

        if scaler is not None:
            with torch.cuda.amp.autocast():
                logits = model(x)
                loss = seg_loss(logits, y)
            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()
        else:
            logits = model(x)
            loss = seg_loss(logits, y)
            loss.backward()
            optimizer.step()

        acc.update(logits.detach(), y, loss.item())

    return acc.compute()


def make_loader(rows, img_size, batch_size, workers, scenario, train, banddrop):
    ds = SnowDataset(
        rows=rows,
        img_size=img_size,
        scenario=scenario,
        train=train,
        banddrop=banddrop,
    )
    return DataLoader(
        ds,
        batch_size=batch_size,
        shuffle=train,
        num_workers=workers,
        pin_memory=True,
        drop_last=False,
    )


def save_json(path, obj):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(obj, indent=2), encoding="utf-8")
    tmp.replace(path)


def main():
    ap = argparse.ArgumentParser()

    ap.add_argument("--manifest", required=True)
    ap.add_argument("--outdir", required=True)

    ap.add_argument("--model", choices=["unet", "aspp", "tinyvit"], required=True)
    ap.add_argument("--split", choices=["random", "region"], required=True)

    ap.add_argument("--img-size", type=int, default=256)
    ap.add_argument("--epochs", type=int, default=20)
    ap.add_argument("--patience", type=int, default=5)
    ap.add_argument("--batch-size", type=int, default=16)
    ap.add_argument("--num-workers", type=int, default=4)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--weight-decay", type=float, default=1e-4)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--label-fraction", type=float, default=1.0)
    ap.add_argument("--banddrop", action="store_true")
    ap.add_argument("--max-train-samples", type=int, default=0)
    ap.add_argument("--max-val-samples", type=int, default=0)

    args = ap.parse_args()

    set_seed(args.seed)

    outdir = Path(args.outdir)
    outdir.mkdir(parents=True, exist_ok=True)

    config_path = outdir / "config.json"
    metrics_path = outdir / "metrics.json"
    history_path = outdir / "history.csv"
    best_path = outdir / "best.pt"

    if metrics_path.exists():
        print("SKIP existing:", metrics_path)
        return

    save_json(config_path, vars(args))

    rows = load_manifest(args.manifest)
    train_rows = select_split(rows, args.split, "train")
    val_rows = select_split(rows, args.split, "val")
    test_rows = select_split(rows, args.split, "test")

    train_rows = label_fraction_subset(train_rows, args.label_fraction, args.seed)

    if args.max_train_samples > 0:
        train_rows = train_rows[:args.max_train_samples]
    if args.max_val_samples > 0:
        val_rows = val_rows[:args.max_val_samples]
        test_rows = test_rows[:args.max_val_samples]

    print("Train:", len(train_rows), "Val:", len(val_rows), "Test:", len(test_rows))
    print("Model:", args.model, "Split:", args.split, "BandDrop:", args.banddrop, "Frac:", args.label_fraction)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print("Device:", device)

    model = build_model(args.model, in_ch=S2_CHANNELS).to(device)
    n_params = sum(p.numel() for p in model.parameters())
    print("Parameters:", n_params)

    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=max(1, args.epochs))

    use_amp = device.type == "cuda"
    scaler = torch.cuda.amp.GradScaler() if use_amp else None

    train_loader = make_loader(train_rows, args.img_size, args.batch_size, args.num_workers, "full", True, args.banddrop)
    val_loader = make_loader(val_rows, args.img_size, args.batch_size, args.num_workers, "full", False, False)

    best_miou = -1
    bad_epochs = 0
    history = []

    with history_path.open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=[
            "epoch", "train_loss", "train_miou", "train_dice_snow", "val_loss", "val_miou", "val_dice_snow", "lr"
        ])
        w.writeheader()

    start_time = time.time()

    for epoch in range(1, args.epochs + 1):
        print(f"\nEpoch {epoch}/{args.epochs}")

        train_m = train_one_epoch(model, train_loader, optimizer, device, scaler)
        val_m = run_eval(model, val_loader, device)
        scheduler.step()

        row = {
            "epoch": epoch,
            "train_loss": train_m["loss"],
            "train_miou": train_m["miou"],
            "train_dice_snow": train_m["dice_snow"],
            "val_loss": val_m["loss"],
            "val_miou": val_m["miou"],
            "val_dice_snow": val_m["dice_snow"],
            "lr": optimizer.param_groups[0]["lr"],
        }
        history.append(row)

        with history_path.open("a", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(row.keys()))
            w.writerow(row)

        print("train:", {k: round(train_m[k], 4) for k in ["loss", "miou", "dice_snow", "ece"]})
        print("val  :", {k: round(val_m[k], 4) for k in ["loss", "miou", "dice_snow", "ece"]})

        if val_m["miou"] > best_miou:
            best_miou = val_m["miou"]
            bad_epochs = 0
            torch.save({
                "model": model.state_dict(),
                "args": vars(args),
                "best_miou": best_miou,
                "epoch": epoch,
                "n_params": n_params,
            }, best_path)
            print("Saved best:", best_path)
        else:
            bad_epochs += 1
            print("No improvement:", bad_epochs, "/", args.patience)

        if bad_epochs >= args.patience:
            print("Early stopping.")
            break

    # Load best
    ckpt = torch.load(best_path, map_location=device)
    model.load_state_dict(ckpt["model"])

    # Evaluate missing-band robustness without retraining.
    evals = {}
    for scenario in SCENARIOS:
        print(f"\nFinal evaluation scenario={scenario}")

        val_loader_s = make_loader(val_rows, args.img_size, args.batch_size, args.num_workers, scenario, False, False)
        test_loader_s = make_loader(test_rows, args.img_size, args.batch_size, args.num_workers, scenario, False, False)

        evals[f"val_{scenario}"] = run_eval(model, val_loader_s, device)
        evals[f"test_{scenario}"] = run_eval(model, test_loader_s, device)

        print("test", scenario, {k: round(evals[f"test_{scenario}"][k], 4) for k in ["miou", "dice_snow", "f1_snow", "ece"]})

    # Shift degradation relative to val_full/test_full.
    full_test = evals["test_full"]["miou"]
    for scenario in SCENARIOS:
        s = evals[f"test_{scenario}"]["miou"]
        evals[f"test_{scenario}"]["delta_vs_full_miou_pct"] = (full_test - s) / max(1e-8, full_test) * 100.0

    result = {
        "config": vars(args),
        "n_params": n_params,
        "best_epoch": ckpt["epoch"],
        "best_val_miou": ckpt["best_miou"],
        "runtime_sec": time.time() - start_time,
        "num_train": len(train_rows),
        "num_val": len(val_rows),
        "num_test": len(test_rows),
        "evals": evals,
    }

    save_json(metrics_path, result)
    print("\nSaved metrics:", metrics_path)


if __name__ == "__main__":
    main()
PY

chmod +x "$CODE/scripts/train.py"

# ============================================================
# aggregate_results.py
# ============================================================

cat > "$CODE/scripts/aggregate_results.py" <<'PY'
#!/usr/bin/env python3
import argparse
import csv
import json
from pathlib import Path

def flat_metrics(path):
    obj = json.loads(Path(path).read_text())
    cfg = obj["config"]
    row = {
        "run": str(Path(path).parent.name),
        "model": cfg["model"],
        "split": cfg["split"],
        "seed": cfg["seed"],
        "label_fraction": cfg["label_fraction"],
        "banddrop": cfg["banddrop"],
        "n_params": obj.get("n_params"),
        "best_epoch": obj.get("best_epoch"),
        "runtime_sec": obj.get("runtime_sec"),
        "num_train": obj.get("num_train"),
        "num_val": obj.get("num_val"),
        "num_test": obj.get("num_test"),
    }

    for name, m in obj["evals"].items():
        for k in ["miou", "iou_snow", "dice_snow", "f1_snow", "precision_snow", "recall_snow", "accuracy", "ece", "delta_vs_full_miou_pct"]:
            if k in m:
                row[f"{name}_{k}"] = m[k]
    return row

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", required=True)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    paths = sorted(Path(args.runs).glob("*/metrics.json"))
    rows = [flat_metrics(p) for p in paths]

    if not rows:
        print("No metrics found.")
        return

    keys = sorted(set().union(*[r.keys() for r in rows]))
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)

    with out.open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=keys)
        w.writeheader()
        w.writerows(rows)

    print("Saved:", out)
    print("Rows:", len(rows))

if __name__ == "__main__":
    main()
PY

chmod +x "$CODE/scripts/aggregate_results.py"

# ============================================================
# 01_preview.py
# ============================================================

cat > "$CODE/scripts/01_preview.py" <<'PY'
#!/usr/bin/env python3
import argparse
import random
from pathlib import Path

import numpy as np
import tifffile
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
PY

chmod +x "$CODE/scripts/01_preview.py"

# ============================================================
# run_experiments.sh
# ============================================================

cat > "$CODE/run_experiments.sh" <<'EOF'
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
EOF

chmod +x "$CODE/run_experiments.sh"

# ============================================================
# run_preview.sh
# ============================================================

cat > "$CODE/run_preview.sh" <<'EOF'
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
EOF

chmod +x "$CODE/run_preview.sh"

echo
echo "DONE creating code."
echo "Next:"
echo "  bash $CODE/setup_env.sh"
echo "  bash $CODE/run_preview.sh"
echo "  EPOCHS=20 BATCH=16 bash $CODE/run_experiments.sh"

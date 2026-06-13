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

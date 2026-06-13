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

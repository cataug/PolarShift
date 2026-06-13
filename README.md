# PolarShift-Bench

[![Python](https://img.shields.io/badge/Python-3.10%2B-blue.svg)](https://www.python.org/)
[![PyTorch](https://img.shields.io/badge/PyTorch-Segmentation-ee4c2c.svg)](https://pytorch.org/)
[![Remote Sensing](https://img.shields.io/badge/Task-Snow%20Segmentation-2A9D8F.svg)](#)
[![Sentinel-2](https://img.shields.io/badge/Data-Sentinel--2-4C78A8.svg)](#)
[![Benchmark](https://img.shields.io/badge/Benchmark-Shift%20Robustness-B279A2.svg)](#)

**PolarShift-Bench** is a compact benchmark and evaluation pipeline for studying **snow-cover segmentation under geographic and spectral distribution shifts** in Sentinel-2 imagery.

The project focuses on a practical question:

> Do segmentation models that perform well on random Earth-observation splits remain reliable when deployed on unseen high-latitude or cryosphere-like regions, or when spectral bands are missing/degraded?

The repository contains code for dataset manifest construction, preview generation, model training, region-held-out evaluation, missing-band stress tests, label-efficiency experiments, BandDrop robustness training, result aggregation, and paper-ready visualization.

---

## Highlights

- **Shift-aware snow segmentation benchmark**
  - Random in-domain split
  - Region-held-out geographic split
  - Missing-band robustness evaluation
  - Label-efficiency protocol

- **Compact but complete model suite**
  - U-Net baseline
  - ASPPNet / DeepLab-style baseline
  - TinyViT segmentation baseline

- **BandDrop robustness training**
  - Randomly masks Sentinel-2 spectral groups during training
  - Evaluates robustness to missing NIR, missing SWIR, and RGB-only inputs

- **Automatic experiment scheduling**
  - Resume / skip existing runs
  - Dynamic GPU availability checks
  - Per-run logs and aggregated CSV summaries

- **Paper-ready outputs**
  - Result tables
  - Robustness heatmaps
  - BandDrop comparison plots
  - Runtime / performance visualizations

---

## Repository Structure

```text
PolarShift/
├── code/
│   └── polarshift_lite/
│       ├── scripts/
│       │   ├── 00_make_manifest.py
│       │   ├── 01_preview.py
│       │   ├── train.py
│       │   └── aggregate_results.py
│       ├── data/
│       │   └── manifest.csv
│       ├── setup_env.sh
│       ├── run_experiments.sh
│       └── dynamic_gpu_scheduler.py
│
├── runs_polarshift_lite/
│   ├── all_results.csv
│   └── FIGURES_PAPER/
│
├── runs_polarshift_smoke3/
│   └── all_results.csv
│
├── preview_final/
├── preview_smoke/
├── logs/
├── Check.ipynb
├── Visual.ipynb
├── create_polars_code.sh
├── run_method_smoke3.sh
├── run_smoke_preview.sh
└── wait_then_run_full.sh

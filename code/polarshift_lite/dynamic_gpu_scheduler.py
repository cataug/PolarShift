#!/usr/bin/env python3
import os
import time
import json
import shlex
import argparse
import subprocess
from pathlib import Path
from datetime import datetime


def run_cmd(cmd, check=False):
    p = subprocess.run(
        cmd,
        shell=True,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
    )
    if check and p.returncode != 0:
        raise RuntimeError(p.stdout)
    return p.stdout.strip()


def gpu_info():
    """
    Returns list of dicts:
    {
      index, name, mem_total, mem_used, mem_free, util
    }
    """
    cmd = (
        "nvidia-smi "
        "--query-gpu=index,name,memory.total,memory.used,memory.free,utilization.gpu "
        "--format=csv,noheader,nounits"
    )
    out = run_cmd(cmd)

    gpus = []
    for line in out.splitlines():
        parts = [x.strip() for x in line.split(",")]
        if len(parts) < 6:
            continue
        gpus.append({
            "index": int(parts[0]),
            "name": parts[1],
            "mem_total": int(parts[2]),
            "mem_used": int(parts[3]),
            "mem_free": int(parts[4]),
            "util": int(parts[5]),
        })
    return gpus


def active_children(children):
    alive = []
    finished = []

    for job, proc, log_f in children:
        ret = proc.poll()
        if ret is None:
            alive.append((job, proc, log_f))
        else:
            log_f.close()
            finished.append((job, ret))

    return alive, finished


def job_name(job):
    bdtag = "banddrop" if job["banddrop"] else "nobanddrop"
    frac = f"{job['label_fraction']:.2f}"
    if frac == "1.00":
        frac_tag = "100"
    else:
        frac_tag = frac.replace("0.", "").replace(".", "")
    return f"{job['model']}_{job['split']}_frac{frac_tag}_{bdtag}_seed{job['seed']}"


def build_jobs(seed=42):
    jobs = []

    # Block 1: main baselines
    for model in ["unet", "aspp", "tinyvit"]:
        for split in ["random", "region"]:
            jobs.append({
                "model": model,
                "split": split,
                "label_fraction": 1.00,
                "banddrop": False,
                "seed": seed,
            })

    # Block 2: label efficiency
    for model in ["unet", "tinyvit"]:
        for frac in [0.10, 0.25]:
            jobs.append({
                "model": model,
                "split": "region",
                "label_fraction": frac,
                "banddrop": False,
                "seed": seed,
            })

    # Block 3: BandDrop ablation
    for split in ["random", "region"]:
        jobs.append({
            "model": "tinyvit",
            "split": split,
            "label_fraction": 1.00,
            "banddrop": True,
            "seed": seed,
        })

    return jobs


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--base", default="/home/tahiti/PolarShift")
    ap.add_argument("--seed", type=int, default=42)

    ap.add_argument("--max-parallel", type=int, default=1)
    ap.add_argument("--min-free-mb", type=int, default=16000)
    ap.add_argument("--max-util", type=int, default=40)
    ap.add_argument("--poll-sec", type=int, default=30)

    ap.add_argument("--epochs", type=int, default=20)
    ap.add_argument("--patience", type=int, default=5)
    ap.add_argument("--batch", type=int, default=16)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--img-size", type=int, default=256)
    ap.add_argument("--lr", type=float, default=1e-3)

    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args()

    base = Path(args.base)
    code = base / "code" / "polarshift_lite"
    py = base / ".polars_env" / "bin" / "python"
    runs = base / "runs_polarshift_lite"
    logs = base / "logs" / "polarshift_scheduler"
    manifest = code / "data" / "manifest.csv"

    train_py = code / "scripts" / "train.py"
    make_manifest_py = code / "scripts" / "00_make_manifest.py"
    agg_py = code / "scripts" / "aggregate_results.py"
    data_root = base / "raw" / "global_sentinel2_snow" / "extracted"

    runs.mkdir(parents=True, exist_ok=True)
    logs.mkdir(parents=True, exist_ok=True)

    if not py.exists():
        raise RuntimeError(f"Python env not found: {py}. Run setup_env.sh first.")

    if not manifest.exists():
        cmd = (
            f"{shlex.quote(str(py))} {shlex.quote(str(make_manifest_py))} "
            f"--root {shlex.quote(str(data_root))} "
            f"--out {shlex.quote(str(manifest))} "
            f"--seed {args.seed}"
        )
        print("Creating manifest:")
        print(cmd)
        if not args.dry_run:
            subprocess.check_call(cmd, shell=True)

    jobs = build_jobs(seed=args.seed)

    pending = []
    skipped = []

    for job in jobs:
        name = job_name(job)
        outdir = runs / name
        if (outdir / "metrics.json").exists():
            skipped.append(name)
        else:
            pending.append(job)

    print("=" * 80)
    print("PolarShift dynamic GPU scheduler")
    print("time:", datetime.now().isoformat(timespec="seconds"))
    print("base:", base)
    print("runs:", runs)
    print("logs:", logs)
    print("total jobs:", len(jobs))
    print("skipped existing:", len(skipped))
    print("pending:", len(pending))
    print("max_parallel:", args.max_parallel)
    print("min_free_mb:", args.min_free_mb)
    print("max_util:", args.max_util)
    print("=" * 80)

    if skipped:
        print("\nSkipped:")
        for s in skipped:
            print("  ", s)

    if pending:
        print("\nPending:")
        for j in pending:
            print("  ", job_name(j))

    if args.dry_run:
        return

    children = []
    completed = []
    failed = []

    while pending or children:
        children, just_finished = active_children(children)

        for job, ret in just_finished:
            name = job_name(job)
            if ret == 0 and (runs / name / "metrics.json").exists():
                completed.append(name)
                print(f"[DONE] {name}")
            else:
                failed.append(name)
                print(f"[FAILED] {name} ret={ret}")

        while pending and len(children) < args.max_parallel:
            gpus = gpu_info()
            if not gpus:
                print("No GPUs visible from nvidia-smi.")
                break

            # choose GPU with most free memory and low utilization
            candidates = [
                g for g in gpus
                if g["mem_free"] >= args.min_free_mb and g["util"] <= args.max_util
            ]

            if not candidates:
                print(
                    f"[WAIT] no GPU satisfies free>={args.min_free_mb}MB "
                    f"and util<={args.max_util}. "
                    f"Current: {gpus}"
                )
                break

            gpu = sorted(candidates, key=lambda x: (-x["mem_free"], x["util"]))[0]
            job = pending.pop(0)
            name = job_name(job)
            outdir = runs / name
            outdir.mkdir(parents=True, exist_ok=True)

            bdarg = "--banddrop" if job["banddrop"] else ""

            cmd = (
                f"CUDA_VISIBLE_DEVICES={gpu['index']} "
                f"{shlex.quote(str(py))} {shlex.quote(str(train_py))} "
                f"--manifest {shlex.quote(str(manifest))} "
                f"--outdir {shlex.quote(str(outdir))} "
                f"--model {job['model']} "
                f"--split {job['split']} "
                f"--label-fraction {job['label_fraction']} "
                f"--seed {job['seed']} "
                f"--img-size {args.img_size} "
                f"--epochs {args.epochs} "
                f"--patience {args.patience} "
                f"--batch-size {args.batch} "
                f"--num-workers {args.workers} "
                f"--lr {args.lr} "
                f"{bdarg}"
            )

            log_path = logs / f"{name}.log"
            log_f = open(log_path, "w", buffering=1)

            print()
            print("=" * 80)
            print(f"[LAUNCH] {name}")
            print(f"GPU {gpu['index']} | free={gpu['mem_free']}MB util={gpu['util']}%")
            print("log:", log_path)
            print("cmd:", cmd)
            print("=" * 80)

            log_f.write(f"LAUNCH {datetime.now().isoformat(timespec='seconds')}\n")
            log_f.write(f"GPU: {gpu}\n")
            log_f.write(f"CMD: {cmd}\n\n")

            proc = subprocess.Popen(
                cmd,
                shell=True,
                stdout=log_f,
                stderr=subprocess.STDOUT,
                executable="/bin/bash",
            )

            children.append((job, proc, log_f))

            # Give nvidia-smi a moment to notice allocation.
            time.sleep(5)

        if pending or children:
            time.sleep(args.poll_sec)

    print()
    print("=" * 80)
    print("Scheduler finished.")
    print("completed:", len(completed))
    print("failed:", len(failed))
    print("remaining:", len(pending))
    print("=" * 80)

    if failed:
        print("Failed jobs:")
        for x in failed:
            print("  ", x)

    # aggregate
    cmd = (
        f"{shlex.quote(str(py))} {shlex.quote(str(agg_py))} "
        f"--runs {shlex.quote(str(runs))} "
        f"--out {shlex.quote(str(runs / 'all_results.csv'))}"
    )
    print("\nAggregating:")
    print(cmd)
    subprocess.call(cmd, shell=True)


if __name__ == "__main__":
    main()

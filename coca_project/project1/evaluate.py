"""
Evaluate heart segmentation: Dice vs TotalSegmentator ground truth,
inference timing, and visual examples.

Usage:
  python -m coca_project.project1.evaluate
  python -m coca_project.project1.evaluate --skip-ts-timing # skip TotalSegmentator timing
"""
from __future__ import annotations
import argparse, json, subprocess, sys, tempfile, time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from monai.inferers import sliding_window_inference
from monai.metrics import DiceMetric
from monai.transforms import AsDiscrete

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from coca_project.common_task import config as cfg
from coca_project.common_task.utils import get_logger, mkdirs
from coca_project.project1.train_heart import make_model, PATCH
from coca_project.project1.heart_loader import get_test_loader

log = get_logger("eval")

"""Evaluation code for project 1: heart segmentation. Computes Dice score against"""
def _bench_model(model, tensor, dev, patch, runs=3):
    model.eval()
    times = []
    with torch.no_grad():
        for _ in range(runs):
            t = time.time()
            p = sliding_window_inference(tensor.to(dev), patch, 4, model, overlap=0.5)
            torch.sigmoid(p)
            if dev.type == "cuda":
                torch.cuda.synchronize()
            times.append(time.time() - t)
    return float(np.mean(times))

"""Benchmark TotalSegmentator runtime on the given image, returning seconds or NaN on failure."""
def _bench_ts(img_path, device="cpu"):
    ts = str(Path(sys.executable).parent / "TotalSegmentator")
    with tempfile.TemporaryDirectory() as tmp:
        t = time.time()
        try:
            subprocess.run([ts, "-i", str(img_path), "-o", tmp,
                            "--device", device],
                           check=True, capture_output=True, timeout=600)
        except Exception:
            return float("nan")
        return time.time() - t

"""Pick the best available device for computation."""
def _pick_dev():
    if torch.cuda.is_available(): return torch.device("cuda")
    if hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")

"""Main evaluation function: run model inference, compute metrics, benchmark, and save results."""
def run_eval(out_dir=cfg.OUT_DIR, patch=PATCH,
             ts_device="cpu", skip_ts=False):
    dev = _pick_dev()
    log.info("device: %s", dev)

    tbl = out_dir / "tables"
    ckpt = out_dir / "project1_checkpoints" / "best_heart_model.pth"
    res_dir = out_dir / "project1_results"
    mkdirs(res_dir)

    if not ckpt.exists():
        raise FileNotFoundError(f"checkpoint missing: {ckpt}")

    model = make_model(dev)
    model.load_state_dict(torch.load(ckpt, map_location=dev))
    model.eval()

    test_pq = tbl / "heart_test.parquet"
    test_df = pd.read_parquet(test_pq)
    loader = get_test_loader(test_pq, patch=patch)

    dice_metric = DiceMetric(include_background=False, reduction="mean")
    binarize = AsDiscrete(threshold=0.5)

    results = []
    viz_data = []

    for idx, batch in enumerate(loader):
        imgs = batch["image"].to(dev)
        lbls = batch["label"].to(dev)

        with torch.no_grad():
            raw = sliding_window_inference(imgs, patch, 4, model, overlap=0.5)
            prob = torch.sigmoid(raw)
        pred = binarize(prob)

        dice_metric(pred, lbls)
        d = dice_metric.aggregate().item()
        dice_metric.reset()

        mt = _bench_model(model, imgs, dev, patch)

        row = {"scan_id": test_df.iloc[idx]["scan_id"],
               "dice": round(d, 4), "model_s": round(mt, 3), "ts_s": None}

        if not skip_ts:
            tt = _bench_ts(test_df.iloc[idx]["image_path"], ts_device)
            row["ts_s"] = round(tt, 3) if not np.isnan(tt) else None

        results.append(row)
        ts_str = f"{row['ts_s']:.1f}s" if row["ts_s"] else "-"
        log.info("  %s  dice=%.3f  model=%.2fs  ts=%s",
                 row["scan_id"], d, mt, ts_str)

        if len(viz_data) < 3:
            viz_data.append({"img": imgs[0,0].cpu().numpy(),
                             "gt": lbls[0,0].cpu().numpy(),
                             "pred": pred[0,0].cpu().numpy(),
                             "id": row["scan_id"]})

    rdf = pd.DataFrame(results)
    dices = rdf["dice"]

    summary = {
        "mean_dice": round(float(dices.mean()), 4),
        "median_dice": round(float(dices.median()), 4),
        "std_dice": round(float(dices.std()), 4),
        "min_dice": round(float(dices.min()), 4),
        "max_dice": round(float(dices.max()), 4),
        "n_test": len(rdf),
        "model_time_avg": round(float(rdf["model_s"].mean()), 3),
    }
    if not skip_ts:
        ts_ok = rdf["ts_s"].dropna()
        if len(ts_ok):
            summary["ts_time_avg"] = round(float(ts_ok.mean()), 3)
            summary["speedup_x"] = round(summary["ts_time_avg"] /
                                         max(summary["model_time_avg"], .001), 1)

    rdf.to_csv(res_dir / "eval_per_scan.csv", index=False)
    (res_dir / "eval_metrics.json").write_text(json.dumps(summary, indent=2))

    print("\n" + "=" * 50)
    print("  Heart Segmentation Results")
    print("=" * 50)
    print(f"  scans:       {summary['n_test']}")
    print(f"  mean dice:   {summary['mean_dice']}")
    print(f"  median dice: {summary['median_dice']}")
    print(f"  min dice:    {summary['min_dice']}")
    print(f"  model avg:   {summary['model_time_avg']}s")
    if "ts_time_avg" in summary:
        print(f"  TS avg:      {summary['ts_time_avg']}s")
        print(f"  speedup:     {summary['speedup_x']}x")
    print("=" * 50)

    _plot(viz_data, res_dir / "example_slices.png")
    return summary


def _plot(samples, path):
    if not samples:
        return
    try:
        import matplotlib; matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        return

    n = len(samples)
    fig, ax = plt.subplots(n, 3, figsize=(11, 3.5 * n))
    if n == 1: ax = ax[np.newaxis, :]

    for i, s in enumerate(samples):
        im, gt, pr = s["img"], s["gt"], s["pred"]
        # slice with most heart in GT
        per_z = gt.sum(axis=(1,2)) if gt.ndim == 3 else gt.sum(axis=(0,1))
        z = int(np.argmax(per_z))
        slc = lambda a: a[z] if a.ndim == 3 else a

        ax[i,0].imshow(slc(im), cmap="gray"); ax[i,0].axis("off")
        ax[i,0].set_title(f"{s['id']} z={z}")

        ax[i,1].imshow(slc(im), cmap="gray"); ax[i,1].axis("off")
        ax[i,1].contour(slc(gt), levels=[.5], colors=["lime"], linewidths=1)
        ax[i,1].set_title("ground truth")

        ax[i,2].imshow(slc(im), cmap="gray"); ax[i,2].axis("off")
        ax[i,2].contour(slc(pr), levels=[.5], colors=["red"], linewidths=1)
        ax[i,2].set_title("prediction")

    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)
    log.info("saved %s", path)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--processed-dir", type=Path, default=cfg.OUT_DIR)
    p.add_argument("--ts-device", default="cpu")
    p.add_argument("--skip-ts-timing", action="store_true")
    a = p.parse_args()
    run_eval(a.processed_dir, ts_device=a.ts_device, skip_ts=a.skip_ts_timing)

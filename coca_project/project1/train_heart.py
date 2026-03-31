#!/usr/bin/env python3
"""
Train a 3D U-Net to segment the whole heart from non-contrast CT.
Uses TotalSegmentator masks as ground truth.

  python -m coca_project.project1.train_heart --epochs 200
"""
from __future__ import annotations
import argparse, sys, time
from pathlib import Path

import torch
from monai.inferers import sliding_window_inference
from monai.losses import DiceCELoss
from monai.metrics import DiceMetric
from monai.networks.nets import UNet
from monai.transforms import AsDiscrete

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from coca_project.common_task import config as cfg
from coca_project.common_task.utils import get_logger, mkdirs
from coca_project.project1.heart_loader import get_train_loader, get_val_loader, PATCH

log = get_logger("train")

# larger than before to get better performance
CHANNELS = (32, 64, 128, 256)
STRIDES = (2, 2, 2)
RES_UNITS = 2

"""Make the 3D U-Net model, returns a PyTorch nn.Module on the appropriate device."""
def make_model(dev):
    m = UNet(spatial_dims=3, in_channels=1, out_channels=1,
             channels=CHANNELS, strides=STRIDES,
             num_res_units=RES_UNITS).to(dev)
    np_ = sum(p.numel() for p in m.parameters())
    log.info("params: %d (%.1fM)", np_, np_/1e6)
    return m


def _device():
    if torch.cuda.is_available():
        return torch.device("cuda")
    if hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")

"""Utility to compute Dice score on the validation set."""
def val_dice(model, loader, dev, patch):
    model.eval()
    metric = DiceMetric(include_background=False, reduction="mean")
    thresh = AsDiscrete(threshold=0.5)
    with torch.no_grad():
        for b in loader:
            x = b["image"].to(dev)
            y = b["label"].to(dev)
            pred = sliding_window_inference(x, patch, 4, model, overlap=0.5)
            pred = thresh(torch.sigmoid(pred))
            metric(pred, y)
    d = metric.aggregate().item()
    metric.reset()
    return d

"""Main training loop that builds model, dataloaders, optimizer, then validates periodically and saves best model."""
def run_training(out_dir=cfg.OUT_DIR, epochs=200, lr=5e-4,
                 bs=2, cache=1.0, patch=PATCH):
    dev = _device()
    log.info("using %s", dev)

    tables = out_dir / "tables"
    ckpt_dir = out_dir / "project1_checkpoints"
    mkdirs(ckpt_dir)

    train_dl = get_train_loader(tables / "heart_train.parquet",
                                patch=patch, bs=bs, cache=cache)
    val_dl = get_val_loader(tables / "heart_val.parquet",
                            patch=patch, cache=cache)

    model = make_model(dev)
    criterion = DiceCELoss(sigmoid=True, lambda_dice=1.0, lambda_ce=1.0)
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs)

    best = 0.0
    for ep in range(1, epochs + 1):
        model.train()
        running_loss, steps = 0.0, 0
        t0 = time.time()

        for batch in train_dl:
            x = batch["image"].to(dev)
            y = batch["label"].to(dev).float()
            optimizer.zero_grad()
            loss = criterion(model(x), y)
            loss.backward()
            optimizer.step()
            running_loss += loss.item()
            steps += 1

        sched.step()
        avg = running_loss / max(steps, 1)
        elapsed = time.time() - t0

        # validate periodically
        if ep % 10 == 0 or ep == epochs:
            d = val_dice(model, val_dl, dev, patch)
            tag = ""
            if d > best:
                best = d
                torch.save(model.state_dict(), ckpt_dir / "best_heart_model.pth")
                tag = " [new best]"
            log.info("ep %3d  loss=%.4f  dice=%.4f%s  (%.0fs)", ep, avg, d, tag, elapsed)
        else:
            log.info("ep %3d  loss=%.4f  (%.0fs)", ep, avg, elapsed)

    log.info("finished. best dice=%.4f", best)
    return best


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--processed-dir", type=Path, default=cfg.OUT_DIR)
    p.add_argument("--epochs", type=int, default=200)
    p.add_argument("--lr", type=float, default=5e-4)
    p.add_argument("--batch", type=int, default=2)
    p.add_argument("--cache", type=float, default=1.0)
    a = p.parse_args()
    run_training(a.processed_dir, a.epochs, a.lr, a.batch, a.cache)

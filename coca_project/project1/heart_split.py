#!/usr/bin/env python3
"""Split heart-segmented scans into train/val/test."""
from __future__ import annotations
import argparse, sys
from pathlib import Path
import pandas as pd
from sklearn.model_selection import train_test_split

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from coca_project.common_task import config as cfg
from coca_project.common_task.utils import get_logger, mkdirs

log = get_logger("heart_split")

"""Perform a train/val/test split on the successfully segmented heart scans, saving parquet files with paths."""
def run(out_dir=cfg.OUT_DIR, seed=cfg.SEED):
    tbl = out_dir / "tables"
    csv = tbl / "heart_index.csv"
    if not csv.exists():
        raise FileNotFoundError(f"{csv} missing")

    df = pd.read_csv(csv)
    ok = df[df["status"] == "success"].copy()
    log.info("using %d scans (%d dropped)", len(ok), len(df) - len(ok))

    if len(ok) < 6:
        raise ValueError(f"need at least 6, got {len(ok)}")

    tv, test = train_test_split(ok, test_size=0.15, random_state=seed)
    train, val = train_test_split(tv, test_size=0.15/0.85, random_state=seed)

    for chunk, name in [(train, "train"), (val, "val"), (test, "test")]:
        c = chunk.copy()
        c["split"] = name
        c.to_parquet(tbl / f"heart_{name}.parquet", index=False)

    log.info("done (seed %d): %d train / %d val / %d test",
             seed, len(train), len(val), len(test))


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--processed-dir", type=Path, default=cfg.OUT_DIR)
    p.add_argument("--seed", type=int, default=cfg.SEED)
    a = p.parse_args()
    run(a.processed_dir, a.seed)

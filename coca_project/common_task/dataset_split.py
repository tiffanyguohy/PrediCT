"""
Stratified train/val/test split for processed COCA scans.
Stratification is on has_calcium (from the final mask, not XML existence).
"""
from __future__ import annotations
from pathlib import Path
import pandas as pd
from sklearn.model_selection import train_test_split

from . import config
from .utils import mkdirs, get_logger

log = get_logger("split")


def run_split(
    processed_dir=config.OUT_DIR,
    ratios=(config.TRAIN_FRAC, config.VAL_FRAC, config.TEST_FRAC),
    seed=config.SEED,
):
    tbl_dir = processed_dir / "tables"
    mkdirs(tbl_dir)

    csv = tbl_dir / "scan_index.csv"
    if not csv.exists():
        raise FileNotFoundError(f"{csv} missing -- run preprocessing first")

    df = pd.read_csv(csv)

    # keep successfully processed scans (missing_xml = valid negative)
    good = df[df["status"].isin(["success", "missing_xml"])].copy()
    dropped = len(df) - len(good)
    if dropped:
        log.info("dropped %d failed scans", dropped)
    if len(good) < 10:
        raise ValueError(f"only {len(good)} usable scans, need at least 10")

    tr_r, va_r, te_r = ratios

    # hold out test first, then split remainder into train + val
    trainval, test = train_test_split(
        good, test_size=te_r, random_state=seed, stratify=good["has_calcium"])

    val_of_rest = va_r / (tr_r + va_r)
    train, val = train_test_split(
        trainval, test_size=val_of_rest, random_state=seed,
        stratify=trainval["has_calcium"])

    # tag and save
    for split_df, tag in [(train, "train"), (val, "val"), (test, "test")]:
        split_df = split_df.copy()
        split_df["split"] = tag
        split_df.to_parquet(tbl_dir / f"{tag}_split.parquet", index=False)

    # print summary
    log.info("split done (seed=%d)", seed)
    for tag, sdf in [("train", train), ("val", val), ("test", test)]:
        npos = sdf["has_calcium"].sum()
        log.info("  %-5s: %3d total, %3d pos, %3d neg (%.0f%% pos)",
                 tag, len(sdf), npos, len(sdf) - npos,
                 100 * npos / max(len(sdf), 1))

    return train, val, test


if __name__ == "__main__":
    run_split()

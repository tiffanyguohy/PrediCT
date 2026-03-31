"""Dataset statistics: counts, distributions, per-split breakdowns."""
from __future__ import annotations

import json
from pathlib import Path
import numpy as np
import pandas as pd

from . import config
from .utils import get_logger

log = get_logger("stats")

"""Helper to summarize a pandas Series with common stats."""
def _summarize(series):
    return dict(min=float(series.min()), max=float(series.max()),
                mean=float(series.mean()), median=float(series.median()),
                std=float(series.std()), n=int(series.count()))

"""Gather and print statistics about the COCA dataset."""
def gather_stats(out_dir=config.OUT_DIR):
    tbl = out_dir / "tables"
    csv_path = tbl / "scan_index.csv"
    if not csv_path.exists():
        raise FileNotFoundError(f"{csv_path} not found")

    df = pd.read_csv(csv_path)
    stats = {}

    # overall
    stats["total"] = len(df)
    stats["by_status"] = {str(k): int(v) for k, v in df["status"].value_counts().items()}
    usable = df[df["status"].isin(["success", "missing_xml"])]
    stats["usable"] = len(usable)

    npos = int(usable["has_calcium"].sum())
    nneg = len(usable) - npos
    stats["positive"] = npos
    stats["negative"] = nneg
    stats["neg_to_pos_ratio"] = round(nneg / max(npos, 1), 2)

    # calcium voxel distribution (positive scans only)
    pos_vox = usable.loc[usable["has_calcium"] == True, "calcium_voxel_count"]  # noqa
    stats["calcium_voxels"] = _summarize(pos_vox) if len(pos_vox) > 0 else "none"

    pos_sl = usable.loc[usable["has_calcium"] == True, "num_calcium_slices"]  # noqa
    if len(pos_sl) > 0:
        stats["calcium_slices"] = _summarize(pos_sl)

    # per-split
    splits = {}
    for name in ("train", "val", "test"):
        pq = tbl / f"{name}_split.parquet"
        if not pq.exists():
            continue
        sdf = pd.read_parquet(pq)
        sp = int(sdf["has_calcium"].sum())
        sn = len(sdf) - sp
        splits[name] = dict(total=len(sdf), pos=sp, neg=sn,
                            pct_pos=round(100 * sp / max(len(sdf), 1), 1))
    stats["splits"] = splits

    # shape + spacing from metadata jsons
    shapes, sps = [], []
    for _, row in usable.iterrows():
        mp = row.get("meta_path")
        if not mp or not Path(mp).exists():
            continue
        with open(mp) as f:
            m = json.load(f)
        if "new_shape" in m:
            shapes.append(m["new_shape"])
        if "new_spacing" in m:
            sps.append(m["new_spacing"])

    if shapes:
        arr = np.array(shapes)
        stats["shape"] = {
            ax: {"min": int(arr[:, i].min()), "max": int(arr[:, i].max()),
                 "mean": round(float(arr[:, i].mean()), 1)}
            for i, ax in enumerate(("x", "y", "z"))}
    if sps:
        arr = np.array(sps)
        stats["spacing"] = {
            ax: {"min": round(float(arr[:, i].min()), 3),
                 "max": round(float(arr[:, i].max()), 3),
                 "mean": round(float(arr[:, i].mean()), 3)}
            for i, ax in enumerate(("x", "y", "z"))}

    return stats


def print_stats(stats):
    print("\n" + "=" * 55)
    print("  COCA Dataset Summary")
    print("=" * 55)
    print(f"  Total scans:    {stats['total']}")
    print(f"  Usable:         {stats['usable']}")
    print(f"  Calcium+:       {stats['positive']}")
    print(f"  Calcium-:       {stats['negative']}")
    print(f"  Neg:Pos ratio:  {stats['neg_to_pos_ratio']}:1")

    cv = stats.get("calcium_voxels")
    if isinstance(cv, dict):
        print(f"\n  Calcium voxels (Ca+ scans only):")
        print(f"    min={cv['min']:.0f}  max={cv['max']:.0f}  "
              f"mean={cv['mean']:.0f}  median={cv['median']:.0f}")

    if stats.get("splits"):
        print(f"\n  Splits:")
        for nm, s in stats["splits"].items():
            print(f"    {nm:5s}: {s['total']:3d} total | "
                  f"{s['pos']:3d} pos | {s['neg']:3d} neg "
                  f"({s['pct_pos']:.1f}%)")
    print("=" * 55 + "\n")


def run_statistics(processed_dir=config.OUT_DIR):
    stats = gather_stats(processed_dir)

    out_path = processed_dir / "tables" / "dataset_stats.json"
    out_path.write_text(json.dumps(stats, indent=2))
    log.info("saved %s", out_path)

    print_stats(stats)

    # make histogram
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt

        df = pd.read_csv(processed_dir / "tables" / "scan_index.csv")
        vox = df.loc[df["has_calcium"] == True, "calcium_voxel_count"]  # noqa
        if len(vox) > 0:
            fig, ax = plt.subplots(figsize=(7, 3.5))
            ax.hist(vox, bins=30, edgecolor="k", alpha=0.7)
            ax.set_xlabel("calcium voxel count")
            ax.set_ylabel("scans")
            ax.set_title("calcium voxel distribution (positive cases)")
            fig.tight_layout()
            hp = processed_dir / "tables" / "calcium_hist.png"
            fig.savefig(hp, dpi=150)
            plt.close(fig)
            log.info("histogram -> %s", hp)
    except ImportError:
        pass

    return stats


if __name__ == "__main__":
    run_statistics()

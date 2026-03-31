#!/usr/bin/env python3
"""
Main CLI for the COCA preprocessing pipeline.

Examples:
  python -m coca_project.common_task.run_pipeline --steps all --max-scans 5
  python -m coca_project.common_task.run_pipeline --steps preprocess --max-scans 20
  python -m coca_project.common_task.run_pipeline --steps split stats verify-loader
"""

import argparse, sys, time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from coca_project.common_task import config
from coca_project.common_task.utils import get_logger

log = get_logger("pipeline")


def parse_args():
    p = argparse.ArgumentParser(description="COCA preprocessing pipeline")
    p.add_argument("--steps", nargs="+", default=["all"],
                   choices=["preprocess", "split", "stats", "verify-loader", "all"])
    p.add_argument("--project-root", type=Path, default=config.PROJECT_ROOT)
    p.add_argument("--raw-data-dir", type=Path, default=config.RAW_DATA_DIR,
                   help="Gated_release_final directory")
    p.add_argument("--processed-dir", type=Path, default=config.OUT_DIR)
    p.add_argument("--max-scans", type=int, default=None)
    p.add_argument("--seed", type=int, default=config.SEED)
    p.add_argument("--cache-rate", type=float, default=config.CACHE)
    p.add_argument("--negative-keep-ratio", type=float, default=config.NEG_KEEP)
    p.add_argument("--target-spacing", type=str,
                   default=",".join(str(s) for s in config.SPACING),
                   help="x,y,z in mm (default 0.7,0.7,3.0)")
    return p.parse_args()


def do_preprocess(args):
    from coca_project.common_task.preprocessing import run_preprocessing
    spacing = [float(x) for x in args.target_spacing.split(",")]
    run_preprocessing(
        dicom_root=args.raw_data_dir / "patient",
        xml_root=args.raw_data_dir / "calcium_xml",
        out_dir=args.processed_dir,
        target_spacing=spacing,
        max_scans=args.max_scans)


def do_split(args):
    from coca_project.common_task.dataset_split import run_split
    run_split(processed_dir=args.processed_dir, seed=args.seed)


def do_stats(args):
    from coca_project.common_task.dataset_statistics import run_statistics
    run_statistics(processed_dir=args.processed_dir)


def do_verify_loader(args):
    from coca_project.common_task.segmentation_dataloader import build_train_loader

    pq = args.processed_dir / "tables" / "train_split.parquet"
    if not pq.exists():
        log.error("train_split.parquet not found, run split first")
        return

    log.info("building train loader (cache=%.1f) ...", args.cache_rate)
    loader = build_train_loader(
        str(pq), cache=args.cache_rate,
        neg_keep=args.negative_keep_ratio, seed=args.seed)

    log.info("pulling one batch ...")
    batch = next(iter(loader))
    imgs, lbls = batch["image"], batch["label"]

    print("\n" + "=" * 55)
    print("  Loader Check")
    print("=" * 55)
    print(f"  image: {list(imgs.shape)}  dtype={imgs.dtype}")
    print(f"  label: {list(lbls.shape)}  dtype={lbls.dtype}")
    print(f"  intensity range: [{imgs.min().item():.4f}, {imgs.max().item():.4f}]")
    print(f"  label values: {lbls.unique().tolist()}")
    for i in range(imgs.shape[0]):
        npos = int((lbls[i] > 0).sum())
        ntot = int(lbls[i].numel())
        print(f"  sample {i}: {npos} pos voxels ({100*npos/ntot:.4f}%)")
    print("=" * 55 + "\n")


STEPS = {
    "preprocess": do_preprocess,
    "split": do_split,
    "stats": do_stats,
    "verify-loader": do_verify_loader,
}
ALL = ["preprocess", "split", "stats", "verify-loader"]


def main():
    args = parse_args()
    todo = ALL if "all" in args.steps else args.steps
    log.info("steps: %s", todo)
    t0 = time.time()
    for name in todo:
        log.info(">> %s", name)
        t1 = time.time()
        STEPS[name](args)
        log.info("   %s finished (%.1fs)", name, time.time() - t1)
    log.info("all done in %.1fs", time.time() - t0)


if __name__ == "__main__":
    main()

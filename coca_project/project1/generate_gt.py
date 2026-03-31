"""
Runs TotalSegmentator on preprocessed COCA scans to get heart + aorta
ground truth masks. This merges them, fills holes, dilates a bit, saves as nifti.

Usage:
  python -m coca_project.project1.generate_gt --max-scans 50
"""
from __future__ import annotations
import argparse, json, subprocess, sys, tempfile
from pathlib import Path

import numpy as np
import pandas as pd
import SimpleITK as sitk
from scipy import ndimage
from tqdm import tqdm

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from coca_project.common_task import config as cfg
from coca_project.common_task.utils import get_logger, mkdirs

log = get_logger("gt")

DILATE_MM = 5.0


def _call_ts(nii_in, out_dir, device):
    ts = str(Path(sys.executable).parent / "TotalSegmentator")
    try:
        subprocess.run([ts, "-i", str(nii_in), "-o", str(out_dir),
                        "--device", device],
                       check=True, capture_output=True, timeout=600)
        return True
    except subprocess.CalledProcessError as exc:
        msg = exc.stderr.decode()[:300] if exc.stderr else str(exc)
        log.warning("ts error: %s", msg)
    except subprocess.TimeoutExpired:
        log.warning("ts timeout (600s)")
    return False


def _merge_labels(ts_dir, ref):
    """Merge heart + aorta into one binary mask, fill holes, dilate."""
    shape = sitk.GetArrayFromImage(ref).shape
    out = np.zeros(shape, dtype=np.uint8)

    for name in ("heart", "aorta"):
        f = Path(ts_dir) / f"{name}.nii.gz"
        if not f.exists():
            continue
        seg = sitk.ReadImage(str(f))
        if seg.GetSize() != ref.GetSize():
            rs = sitk.ResampleImageFilter()
            rs.SetReferenceImage(ref)
            rs.SetInterpolator(sitk.sitkNearestNeighbor)
            seg = rs.Execute(seg)
        out |= (sitk.GetArrayFromImage(seg) > 0).astype(np.uint8)

    if not out.any():
        return None

    out = ndimage.binary_fill_holes(out).astype(np.uint8)

    sp = ref.GetSpacing()
    iters = max(1, int(round(DILATE_MM / min(sp))))
    out = ndimage.binary_dilation(out, iterations=iters).astype(np.uint8)
    return out


def run(processed_dir=cfg.OUT_DIR, device="cpu", max_scans=None):
    img_root = processed_dir / "images"
    tbl = processed_dir / "tables"
    mkdirs(tbl)

    dirs = sorted(d for d in img_root.iterdir() if d.is_dir())
    if max_scans:
        dirs = dirs[:max_scans]

    # skip stuff we already did
    csv_path = tbl / "heart_index.csv"
    already = set()
    if csv_path.exists():
        prev = pd.read_csv(csv_path)
        already = set(prev.loc[prev["status"] == "success", "scan_id"])
        log.info("found %d already done", len(already))

    rows = []
    for d in tqdm(dirs, desc="running TS"):
        sid = d.name
        nii = d / f"{sid}_img.nii.gz"
        mask_out = d / f"{sid}_heart.nii.gz"

        r = {"scan_id": sid, "image_path": str(nii),
             "heart_mask_path": "", "status": "pending"}

        if sid in already and mask_out.exists():
            r["heart_mask_path"] = str(mask_out)
            r["status"] = "success"
            rows.append(r)
            continue

        if not nii.exists():
            r["status"] = "no_image"
            rows.append(r)
            continue

        ref = sitk.ReadImage(str(nii))
        with tempfile.TemporaryDirectory() as tmp:
            if not _call_ts(nii, tmp, device):
                r["status"] = "ts_failed"
                rows.append(r)
                continue
            mask = _merge_labels(tmp, ref)

        if mask is None:
            r["status"] = "empty_mask"
            rows.append(r)
            continue

        sitk_mask = sitk.GetImageFromArray(mask)
        sitk_mask.CopyInformation(ref)
        sitk.WriteImage(sitk_mask, str(mask_out), useCompression=True)

        r["heart_mask_path"] = str(mask_out.resolve())
        r["status"] = "success"
        rows.append(r)
        log.info("  %s ok (%d voxels)", sid, int(mask.sum()))

    df = pd.DataFrame(rows)
    df.to_csv(csv_path, index=False)
    n_ok = (df["status"] == "success").sum()
    log.info("done: %d/%d succeeded -> %s", n_ok, len(df), csv_path)
    return df


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--processed-dir", type=Path, default=cfg.OUT_DIR)
    ap.add_argument("--device", default="cpu", choices=["cpu", "gpu", "mps"])
    ap.add_argument("--max-scans", type=int, default=None)
    a = ap.parse_args()
    run(a.processed_dir, a.device, a.max_scans)

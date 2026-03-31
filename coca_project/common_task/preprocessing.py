"""
Preprocessing pipeline for the COCA gated calcium scoring dataset.
DICOM -> NIfTI conversion, calcium mask extraction from XML annotations,
and resampling to a uniform voxel grid. Images are saved in raw HU --
windowing happens later in the data loader.
"""
from __future__ import annotations

import json, plistlib
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import SimpleITK as sitk
from tqdm import tqdm

from . import config
from .utils import mkdirs, make_id, read_dicom, resample, get_logger

log = get_logger("preprocess")


def _extract_mask_from_xml(xml_path, vol_shape):
    """
    Read the COCA plist XML and draw calcium ROI polygons into a 3D binary mask.
    vol_shape should be (z, y, x) matching the DICOM array layout.

    Returns (mask, list_of_slices_with_calcium, list_of_warnings).
    """
    nz, ny, nx = vol_shape
    mask = np.zeros(vol_shape, dtype=np.uint8)
    slices_hit = set()
    warns = []

    if not xml_path.exists():
        return mask, [], ["xml_not_found"]

    try:
        with open(xml_path, "rb") as fh:
            plist = plistlib.load(fh)
    except Exception as exc:
        return mask, [], [f"xml_parse_error: {exc}"]

    for entry in plist.get("Images", []):
        z = int(entry.get("ImageIndex", -1))
        if z < 0 or z >= nz:
            warns.append(f"bad_slice_idx:{z}")
            continue

        for roi in entry.get("ROIs", []):
            raw_pts = roi.get("Point_px", [])
            if not raw_pts:
                continue

            # parse "(x, y)" strings into coordinate pairs
            coords = []
            for s in raw_pts:
                xy = s.replace("(", "").replace(")", "").split(",")
                if len(xy) == 2:
                    coords.append([float(xy[0]), float(xy[1])])
            if not coords:
                continue

            pts = np.array(coords, dtype=np.int32)
            canvas = np.zeros((ny, nx), dtype=np.uint8)

            if len(pts) > 2:
                cv2.fillPoly(canvas, [pts], 1)
            else:
                # single or two-point annotation -- just mark the pixels
                for p in pts:
                    if 0 <= p[0] < nx and 0 <= p[1] < ny:
                        canvas[int(p[1]), int(p[0])] = 1

            if canvas.any():
                mask[z] = np.logical_or(mask[z], canvas).astype(np.uint8)
                slices_hit.add(z)

    return mask, sorted(slices_hit), warns


def find_series(dicom_root, min_dcm=config.MIN_DCM):
    """Walk dicom_root and return [(patient_id, series_folder), ...]"""
    log.info("scanning %s ...", dicom_root)
    found = []
    visited = set()
    for dcm in Path(dicom_root).rglob("*.dcm"):
        d = dcm.parent
        if d in visited:
            continue
        visited.add(d)
        if len(list(d.glob("*.dcm"))) >= min_dcm:
            try:
                pid = d.relative_to(dicom_root).parts[0]
            except (ValueError, IndexError):
                pid = d.name
            found.append((pid, d))
    log.info("found %d series", len(found))
    return found


def _handle_one_scan(pid, series_folder, xml_dir, out_img_dir, spacing):
    """
    Load DICOM, build calcium mask, resample both, write NIfTI + metadata.
    Returns a dict for the scan index CSV.
    """
    sid = make_id(str(series_folder.resolve()), pid)
    dest = out_img_dir / sid
    mkdirs(dest)

    info = dict(scan_id=sid, patient_id=pid, image_path="", mask_path="",
                meta_path="", has_calcium=False, calcium_voxel_count=0,
                num_calcium_slices=0, status="success")

    # load DICOM
    try:
        vol = read_dicom(series_folder)
    except Exception as e:
        log.warning("patient %s: DICOM failed -- %s", pid, e)
        info["status"] = "dicom_failed"
        return info

    arr = sitk.GetArrayFromImage(vol)
    orig_spacing = list(vol.GetSpacing())
    orig_shape = list(vol.GetSize())

    # parse XML annotations
    xml_file = xml_dir / f"{pid}.xml"
    mask_arr, seg_slices, warns = _extract_mask_from_xml(xml_file, arr.shape)

    if any("xml_parse_error" in w for w in warns):
        info["status"] = "parse_failed"
        return info

    has_xml = xml_file.exists()
    vox_before = int(mask_arr.sum())

    if has_xml and vox_before == 0:
        warns.append("xml_present_but_empty_mask")

    # resample to target grid (raw HU, no clipping)
    try:
        img_res = resample(vol, spacing, mask=False)
        mask_sitk = sitk.GetImageFromArray(mask_arr)
        mask_sitk.CopyInformation(vol)
        mask_res = resample(mask_sitk, spacing, mask=True)
    except Exception as e:
        log.warning("patient %s: resample failed -- %s", pid, e)
        info["status"] = "resample_failed"
        return info

    mask_res_arr = sitk.GetArrayFromImage(mask_res)
    vox_after = int((mask_res_arr > 0).sum())
    slices_after = int(np.any(mask_res_arr > 0, axis=(1, 2)).sum())

    # write the output files
    img_out = dest / f"{sid}_img.nii.gz"
    seg_out = dest / f"{sid}_seg.nii.gz"
    meta_out = dest / f"{sid}_meta.json"

    sitk.WriteImage(img_res, str(img_out), useCompression=True)
    sitk.WriteImage(mask_res, str(seg_out), useCompression=True)

    meta = {
        "scan_id": sid, "patient_id": pid,
        "orig_shape": orig_shape, "orig_spacing": orig_spacing,
        "new_shape": list(img_res.GetSize()),
        "new_spacing": list(img_res.GetSpacing()),
        "origin": list(img_res.GetOrigin()),
        "direction": list(img_res.GetDirection()),
        "has_calcium": vox_after > 0,
        "calcium_voxels": vox_after,
        "calcium_voxels_pre_resample": vox_before,
        "calcium_slices": slices_after,
        "source": str(series_folder),
        "has_xml": has_xml,
        "status": "success",
        "warnings": warns,
    }
    meta_out.write_text(json.dumps(meta, indent=2))

    info.update(
        image_path=str(img_out.resolve()),
        mask_path=str(seg_out.resolve()),
        meta_path=str(meta_out.resolve()),
        has_calcium=(vox_after > 0),
        calcium_voxel_count=vox_after,
        num_calcium_slices=slices_after,
        status="success" if has_xml else "missing_xml",
    )
    return info


def _spot_check(rows, n=3):
    """Print mask stats for the first n successful scans for checking."""
    ok = [r for r in rows if r["status"] == "success"][:n]
    if not ok:
        return
    log.info("-- spot-checking %d scans --", len(ok))
    for r in ok:
        seg = sitk.ReadImage(r["mask_path"])
        seg_arr = sitk.GetArrayFromImage(seg)
        slices = np.where(np.any(seg_arr > 0, axis=(1, 2)))[0]
        log.info("  %s (patient %s): %d voxels, slices %s",
                 r["scan_id"], r["patient_id"],
                 int((seg_arr > 0).sum()), slices.tolist())


# main processing function that can be called from the script
def run_preprocessing(
    dicom_root=config.DICOM_DIR,
    xml_root=config.XML_DIR,
    out_dir=config.OUT_DIR,
    target_spacing=None,
    max_scans=None,
):
    if target_spacing is None:
        target_spacing = config.SPACING

    img_dir = out_dir / "images"
    tbl_dir = out_dir / "tables"
    mkdirs(img_dir, tbl_dir)

    all_series = find_series(dicom_root)
    if max_scans is not None:
        all_series = all_series[:max_scans]

    rows = []
    for pid, sdir in tqdm(all_series, desc="preprocessing"):
        r = _handle_one_scan(pid, sdir, xml_root, img_dir, target_spacing)
        rows.append(r)

    df = pd.DataFrame(rows)
    csv_out = tbl_dir / "scan_index.csv"
    df.to_csv(csv_out, index=False)
    log.info("wrote %s (%d rows)", csv_out, len(df))

    for status, cnt in df["status"].value_counts().items():
        log.info("  %s: %d", status, cnt)

    _spot_check(rows)
    return df


if __name__ == "__main__":
    run_preprocessing()

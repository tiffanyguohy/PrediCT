from __future__ import annotations
import hashlib, logging
from pathlib import Path
import numpy as np
import SimpleITK as sitk


def make_id(*parts: str, length: int = 12) -> str:
    """SHA1-based deterministic ID from any number of strings."""
    blob = "||".join(parts).encode("utf-8")
    return hashlib.sha1(blob).hexdigest()[:length]


def read_dicom(folder: Path) -> sitk.Image:
    """Read all DICOMs in a folder as a single 3D volume."""
    rdr = sitk.ImageSeriesReader()
    names = rdr.GetGDCMSeriesFileNames(str(folder))
    if not names:
        raise RuntimeError(f"no DICOMs in {folder}")
    rdr.SetFileNames(names)
    return rdr.Execute()


def write_nii(arr, ref_img, path, mask=False):
    """Write numpy array to compressed nifti, borrowing geometry from ref_img."""
    if mask:
        arr = arr.astype(np.uint8)
    out = sitk.GetImageFromArray(arr)
    out.CopyInformation(ref_img)
    sitk.WriteImage(out, str(path), useCompression=True)


def resample(vol, spacing, mask=False):
    """Resample volume to the given spacing. Linear for images, NN for masks."""
    orig_sp = vol.GetSpacing()
    orig_sz = vol.GetSize()
    new_sz = [max(1, int(round(orig_sz[i] * orig_sp[i] / spacing[i]))) for i in range(3)]

    filt = sitk.ResampleImageFilter()
    filt.SetOutputSpacing(spacing)
    filt.SetSize(new_sz)
    filt.SetOutputDirection(vol.GetDirection())
    filt.SetOutputOrigin(vol.GetOrigin())
    filt.SetTransform(sitk.Transform())
    filt.SetDefaultPixelValue(0)
    filt.SetInterpolator(sitk.sitkNearestNeighbor if mask else sitk.sitkLinear)
    return filt.Execute(vol)


def get_logger(name):
    log = logging.getLogger(name)
    if not log.handlers:
        h = logging.StreamHandler()
        h.setFormatter(logging.Formatter("[%(levelname)s] %(name)s: %(message)s"))
        log.addHandler(h)
    log.setLevel(logging.INFO)
    return log


def mkdirs(*paths):
    for p in paths:
        Path(p).mkdir(parents=True, exist_ok=True)

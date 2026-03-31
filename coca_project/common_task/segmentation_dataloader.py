"""
Data loaders for calcium segmentation training, built on MONAI.

HU windowing happens here (not in preprocessing) so the saved nifti files
stay in raw HU and can be reused for other tasks with different windows.

Class imbalance is handled at two levels:
  1) dataset: all positive scans + a fraction of negatives (train only)
  2) patch: RandCropByPosNegLabeld biases crops toward calcium regions
"""
from __future__ import annotations
from pathlib import Path

import pandas as pd
import torch
from monai.data import CacheDataset, DataLoader
from monai.transforms import (
    AsDiscreted, CastToTyped, Compose, CropForegroundd,
    EnsureChannelFirstd, LoadImaged, RandCropByPosNegLabeld,
    RandFlipd, RandGaussianNoised, RandRotate90d,
    RandScaleIntensityd, RandShiftIntensityd, ScaleIntensityRanged,
    SpatialPadd,
)

from . import config
from .utils import get_logger

log = get_logger("loader")

IMG_LABEL = ["image", "label"]


def _shared_head():
    """Loading + foreground crop + HU normalization (used by all splits)."""
    hu_lo, hu_hi = config.HU_WINDOW
    return [
        LoadImaged(keys=IMG_LABEL),
        EnsureChannelFirstd(keys=IMG_LABEL),
        CropForegroundd(keys=IMG_LABEL, source_key="image",
                        select_fn=lambda x: x > -200, margin=10),
        ScaleIntensityRanged(keys=["image"], a_min=hu_lo, a_max=hu_hi,
                             b_min=0.0, b_max=1.0, clip=True),
    ]


def _cast_and_binarize():
    return [
        CastToTyped(keys=["image"], dtype=torch.float32),
        CastToTyped(keys=["label"], dtype=torch.uint8),
        AsDiscreted(keys=["label"], threshold=0.5),
    ]


def _make_train_tfm(patch):
    return Compose(_shared_head() + [
        # pad first so small volumes don't blow up the random cropper
        SpatialPadd(keys=IMG_LABEL, spatial_size=patch, mode="constant"),
        RandCropByPosNegLabeld(
            keys=IMG_LABEL, label_key="label", spatial_size=patch,
            pos=config.POS_SAMPLE_WEIGHT, neg=config.NEG_SAMPLE_WEIGHT,
            num_samples=config.PATCHES_PER_VOL, allow_smaller=True),
    ] + _cast_and_binarize() + [
        # augmentation -- keep it mild, calcium deposits are tiny
        RandFlipd(keys=IMG_LABEL, spatial_axis=[0], prob=0.5),
        RandFlipd(keys=IMG_LABEL, spatial_axis=[1], prob=0.5),
        RandFlipd(keys=IMG_LABEL, spatial_axis=[2], prob=0.5),
        RandRotate90d(keys=IMG_LABEL, prob=0.5, max_k=3),
        RandGaussianNoised(keys=["image"], prob=0.2, mean=0.0, std=0.05),
        RandScaleIntensityd(keys=["image"], prob=0.2, factors=0.1),
        RandShiftIntensityd(keys=["image"], prob=0.2, offsets=0.1),
    ])


def _make_eval_tfm(patch):
    return Compose(_shared_head() + [
        SpatialPadd(keys=IMG_LABEL, spatial_size=patch, mode="constant"),
    ] + _cast_and_binarize())


def _to_file_list(df):
    return [{"image": r["image_path"], "label": r["mask_path"]}
            for _, r in df.iterrows()]


def _downsample_negatives(df, keep_frac, seed):
    """All positive + keep_frac of negatives. Train set only."""
    pos = df[df["has_calcium"] == True]   # noqa: E712
    neg = df[df["has_calcium"] == False]  # noqa: E712
    neg_kept = neg.sample(frac=keep_frac, random_state=seed)
    out = pd.concat([pos, neg_kept]).reset_index(drop=True)
    log.info("rebalance: %d pos + %d/%d neg -> %d total",
             len(pos), len(neg_kept), len(neg), len(out))
    return out


# --- public API ---

def build_train_loader(train_parquet, patch=config.PATCH, batch=config.BATCH,
                       cache=config.CACHE, workers=config.WORKERS,
                       neg_keep=config.NEG_KEEP, seed=config.SEED):
    df = pd.read_parquet(train_parquet)
    df = _downsample_negatives(df, neg_keep, seed)
    ds = CacheDataset(data=_to_file_list(df),
                      transform=_make_train_tfm(patch), cache_rate=cache)
    return DataLoader(ds, batch_size=batch, shuffle=True,
                      num_workers=workers, pin_memory=True)


def build_val_loader(val_parquet, patch=config.PATCH,
                     cache=config.CACHE, workers=config.WORKERS):
    df = pd.read_parquet(val_parquet)
    ds = CacheDataset(data=_to_file_list(df),
                      transform=_make_eval_tfm(patch), cache_rate=cache)
    return DataLoader(ds, batch_size=1, shuffle=False,
                      num_workers=workers, pin_memory=True)


def build_test_loader(test_parquet, patch=config.PATCH,
                      cache=config.CACHE, workers=config.WORKERS):
    df = pd.read_parquet(test_parquet)
    ds = CacheDataset(data=_to_file_list(df),
                      transform=_make_eval_tfm(patch), cache_rate=cache)
    return DataLoader(ds, batch_size=1, shuffle=False,
                      num_workers=workers, pin_memory=True)

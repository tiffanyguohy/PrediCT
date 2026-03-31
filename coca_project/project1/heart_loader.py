"""
Data loaders for heart segmentation. No class rebalancing needed here
since every scan has a heart (unlike calcium where most scans are negative).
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
    ScaleIntensityRanged, SpatialPadd,
)
from coca_project.common_task import config as cfg
from coca_project.common_task.utils import get_logger

log = get_logger("heart_data")

K = ["image", "label"]
PATCH = (128, 128, 32)
SAMPLES = 4  # patches per volume

"""Helper to build a MONAI CacheDataset and DataLoader for training."""
def _load_and_window():
    lo, hi = cfg.HU_WINDOW
    return [
        LoadImaged(keys=K),
        EnsureChannelFirstd(keys=K),
        CropForegroundd(keys=K, source_key="image",
                        select_fn=lambda x: x > -200, margin=10),
        ScaleIntensityRanged(keys=["image"], a_min=lo, a_max=hi,
                             b_min=0., b_max=1., clip=True),
    ]

"""Define MONAI pipelines for training and validation, with data augmentation for training."""
def _type_fix():
    return [
        CastToTyped(keys=["image"], dtype=torch.float32),
        CastToTyped(keys=["label"], dtype=torch.uint8),
        AsDiscreted(keys=["label"], threshold=0.5),
    ]

"""Helper to build a MONAI CacheDataset and DataLoader for training."""
def _train_pipeline(patch=PATCH):
    return Compose(_load_and_window() + [
        SpatialPadd(keys=K, spatial_size=patch, mode="constant"),
        RandCropByPosNegLabeld(keys=K, label_key="label",
                               spatial_size=patch, pos=1, neg=1,
                               num_samples=SAMPLES, allow_smaller=True),
    ] + _type_fix() + [
        RandFlipd(keys=K, spatial_axis=[0], prob=0.5),
        RandFlipd(keys=K, spatial_axis=[1], prob=0.5),
        RandFlipd(keys=K, spatial_axis=[2], prob=0.5),
        RandRotate90d(keys=K, prob=0.5, max_k=3),
        RandGaussianNoised(keys=["image"], prob=0.15, std=0.03),
    ])

"""Helper to build a MONAI CacheDataset and DataLoader for validation/testing."""
def _val_pipeline(patch=PATCH):
    return Compose(_load_and_window() + [
        SpatialPadd(keys=K, spatial_size=patch, mode="constant"),
    ] + _type_fix())


def _make_dicts(df):
    return [{"image": r["image_path"], "label": r["heart_mask_path"]}
            for _, r in df.iterrows()]

"""Public functions to get DataLoaders for training, validation, and testing."""
def get_train_loader(pq, patch=PATCH, bs=2, cache=1.0, nw=0):
    df = pd.read_parquet(pq)
    ds = CacheDataset(_make_dicts(df), _train_pipeline(patch), cache_rate=cache)
    return DataLoader(ds, batch_size=bs, shuffle=True, num_workers=nw, pin_memory=True)

"""Public functions to get DataLoaders for training, validation, and testing."""
def get_val_loader(pq, patch=PATCH, cache=1.0, nw=0):
    df = pd.read_parquet(pq)
    ds = CacheDataset(_make_dicts(df), _val_pipeline(patch), cache_rate=cache)
    return DataLoader(ds, batch_size=1, shuffle=False, num_workers=nw, pin_memory=True)


def get_test_loader(pq, **kw):
    return get_val_loader(pq, **kw)

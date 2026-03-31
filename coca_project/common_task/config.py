# config for the preprocessing + data loading pipeline

from pathlib import Path

# paths -- these are defaults, can be overridden via CLI args
PROJECT_ROOT = Path(__file__).resolve().parents[2]
RAW_DATA_DIR = PROJECT_ROOT / "data" / "cocacoronarycalciumandchestcts-2" / "Gated_release_final"
DICOM_DIR = RAW_DATA_DIR / "patient"
XML_DIR = RAW_DATA_DIR / "calcium_xml"
OUT_DIR = PROJECT_ROOT / "data_processed"

# resampling target (x, y, z) in mm
SPACING = [0.7, 0.7, 3.0]

# HU window for the segmentation loader (applied at load time, not during preprocessing)
HU_WINDOW = (-100, 1000)

# training patches
PATCH = (96, 96, 32)
POS_SAMPLE_WEIGHT = 2   # for RandCropByPosNegLabeld
NEG_SAMPLE_WEIGHT = 1
PATCHES_PER_VOL = 4

# splits
TRAIN_FRAC = 0.70
VAL_FRAC = 0.15
TEST_FRAC = 0.15
SEED = 42

# class rebalancing -- keep this fraction of negatives in the training set
NEG_KEEP = 0.1

# loader settings
BATCH = 2
CACHE = 1.0
WORKERS = 0   # CacheDataset + multiprocessing = pain, keep at 0

# min number of .dcm files to count a folder as a valid series
MIN_DCM = 5

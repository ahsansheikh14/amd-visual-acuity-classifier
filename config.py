"""Shared settings: file paths, column groups and the target class order."""
from pathlib import Path

ROOT = Path(__file__).resolve().parent
RAW_CSV = ROOT / "AMD_longitudinal_MEH_v4.csv"

DATA_DIR = ROOT / "data"
TRAIN_CSV = DATA_DIR / "train.csv"
TEST_CSV = DATA_DIR / "test.csv"
CLEAN_CSV = DATA_DIR / "clean_full.csv"

FIG_DIR = ROOT / "figures"
REPORT_DIR = ROOT / "reports"
MODEL_DIR = ROOT / "models"

RANDOM_STATE = 42
TEST_SIZE = 0.20          # 20% of PATIENTS (not rows) go to the test set

ID_COL = "ID"              # patient ID (both eyes of a patient share it)
TARGET = "grouped_VA"
# Ordered from worst to best vision (ETDRS letters)
CLASS_ORDER = ["0-35", "36-52", "53-69", "ge70"]

# Retinal biomarkers: voxel counts from OCT segmentation
OCT_FEATURES = [
    "Neurosensory", "RPE", "IRF", "SRF", "SHRM",
    "Drusenoid_PED", "Serous_PED", "Fibrovascular_PED",
]
NUMERIC_FEATURES = OCT_FEATURES + ["DaysSinceBaseline"]

# Lesion / fluid volumes are heavily right-skewed (many zeros, long tail) -> log1p.
# Neurosensory and RPE (normal retinal layers) are roughly symmetric -> scaled only.
LOG_FEATURES = ["IRF", "SRF", "SHRM", "Drusenoid_PED", "Serous_PED", "Fibrovascular_PED"]
LINEAR_FEATURES = ["Neurosensory", "RPE", "DaysSinceBaseline"]

# Scans below these volumes are failed segmentations (a real retina is ~6M voxels)
MIN_NEUROSENSORY = 1_000_000
MIN_RPE = 100_000

# Patient / demographic features
CATEGORICAL_FEATURES = ["Eye", "IsFirstTreatedEye", "Gender", "grouped_ethnicity"]
AGE_COL = "grouped_age"
AGE_ORDER = ["50-59", "60-69", "70-79", "ge80"]   # ordinal

ALL_FEATURES = NUMERIC_FEATURES + CATEGORICAL_FEATURES + [AGE_COL]

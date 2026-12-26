"""Central settings for DermaReport. Change values here, not inside other files.

Rule of the project: every threshold / cost / reference level is chosen on the
ISIC validation set ONLY. The external test set (BCN20000 or PH2) is used once.
"""
import os
from pathlib import Path

# ---------------------------------------------------------------- paths
ROOT = Path(__file__).resolve().parents[1]
# Override with environment variables, e.g. on Kaggle:
#   DERMA_DATA=/kaggle/working/datasets   DERMA_OUT=/kaggle/working/outputs
DATA_DIR = Path(os.environ.get("DERMA_DATA", ROOT / "datasets"))
OUT_DIR = Path(os.environ.get("DERMA_OUT", ROOT / "outputs"))

ISIC_DIR = DATA_DIR / "isic2017"
BCN_DIR = DATA_DIR / "bcn20000"
PH2_DIR = DATA_DIR / "ph2"

# ---------------------------------------------------------------- ISIC 2017 layout
# Folder / file names as they appear after unzipping the official files.
ISIC2017 = {
    "train": dict(
        images="ISIC-2017_Training_Data",
        masks="ISIC-2017_Training_Part1_GroundTruth",
        labels="ISIC-2017_Training_Part3_GroundTruth.csv",
    ),
    "val": dict(
        images="ISIC-2017_Validation_Data",
        masks="ISIC-2017_Validation_Part1_GroundTruth",
        labels="ISIC-2017_Validation_Part3_GroundTruth.csv",
    ),
    "test": dict(
        images="ISIC-2017_Test_v2_Data",
        masks="ISIC-2017_Test_v2_Part1_GroundTruth",
        labels="ISIC-2017_Test_v2_Part3_GroundTruth.csv",
    ),
}
# Old host (isic-challenge-data) now returns an HTML "Moved" page, not the zip.
# urllib does not follow <meta refresh>, so a 398-byte .zip is a redirect page.
_S3 = "https://isic-archive.s3.amazonaws.com/challenges/2017/"
ISIC2017_URLS = {
    "train": [_S3 + "ISIC-2017_Training_Data.zip",
              _S3 + "ISIC-2017_Training_Part1_GroundTruth.zip",
              _S3 + "ISIC-2017_Training_Part3_GroundTruth.csv"],
    "val":   [_S3 + "ISIC-2017_Validation_Data.zip",
              _S3 + "ISIC-2017_Validation_Part1_GroundTruth.zip",
              _S3 + "ISIC-2017_Validation_Part3_GroundTruth.csv"],
    "test":  [_S3 + "ISIC-2017_Test_v2_Data.zip",
              _S3 + "ISIC-2017_Test_v2_Part1_GroundTruth.zip",
              _S3 + "ISIC-2017_Test_v2_Part3_GroundTruth.csv"],
}

# ---------------------------------------------------------------- labels
# One question for every dataset: is it melanoma?  1 = melanoma, 0 = anything else.
MELANOMA = 1
NOT_MELANOMA = 0

# ---------------------------------------------------------------- which external set
# Frozen 2026-11-15: PH2 form was down; proposal allows BCN20000 or PH2.
# Do not change after looking at BCN results.
EXTERNAL = "bcn"
BCN_COLLECTION_ID = 249      # ISIC Archive collection "BCN20000"
BCN_MAX_IMAGES = 2000        # stratified subset (seed below), not the full 18,946
BCN_METADATA_URL = f"https://api.isic-archive.com/collections/{BCN_COLLECTION_ID}/metadata/"
BCN_IMAGE_URL = "https://isic-archive.s3.us-east-1.amazonaws.com/images/{isic_id}.jpg"

# ---------------------------------------------------------------- images
IMG_SIZE = 224               # side of the square the networks see
IMG_EXTS = (".jpg", ".jpeg", ".png", ".bmp")

# ---------------------------------------------------------------- reproducibility
SEED = 42
N_SEEDS = 5                  # ResNet18 ensemble size
ENSEMBLE_SEEDS = [SEED + i for i in range(N_SEEDS)]

# ---------------------------------------------------------------- training
BATCH_SIZE = 32
EPOCHS = 15
LR = 1e-4
MC_DROPOUT_PASSES = 20
MC_DROPOUT_P = 0.3            # dropout before the melanoma logit, left on at test time

# U-Net. Four pooling steps, so IMG_SIZE must be divisible by 16.
# base=32 is the model to report. If the GPU quota runs out, rerun with base=16.
UNET_BASE = 32
UNET_THRESHOLD = 0.5          # P(lesion) at or above this becomes a mask pixel
# Trivial baseline: darkest this fraction of non-padding pixels = "lesion".
BASELINE_DARK_PERCENTILE = 25

# Naive Bayes on ABCD (Opinion 2). Cut points are quantiles of the ISIC train split.
# Colours 4, 5, and 6 share one bin: train has only 11 lesions with 5 or 6 colours.
BN_CONTINUOUS_BINS = 3
BN_COLOUR_CAP = 4
BN_LAPLACE = 1.0

# ---------------------------------------------------------------- analysis plan (fix BEFORE testing)
REFERRAL_RATES = [0.10, 0.20, 0.30]   # k% for the equal-workload comparison
F_REF_PERCENTILE = 90                 # "normal" free energy = 90th pct on ISIC val
BOOTSTRAP_RESAMPLES = 1000

# Action costs, in units of one routine review of a benign lesion.
# Missed melanoma = 100. Melanoma left on the routine queue adds a delay of 10.
# An urgent slot costs 3 either way, because the lesion is seen.
# These are the initial asymmetric schedule. λ is not part of this schedule:
# validation will choose λ once p_img exists, so referral can be compared at the
# rates above. Do not revise any of this after looking at ISIC test or BCN.
COST_REPORT_BENIGN = 0.1
COST_REPORT_MELANOMA = 100.0
COST_REVIEW_BENIGN = 1.0
COST_REVIEW_MELANOMA = 11.0
COST_URGENT = 3.0
LAMBDA_G = None

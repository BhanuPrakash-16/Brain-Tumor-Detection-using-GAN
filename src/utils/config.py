"""
Central configuration for Brain Tumour Detection & Classification pipeline.
All hyperparameters, paths, and curriculum stages are defined here.
"""
import os

# ─── Project root (two levels up from this file) ───
PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))

# ─── Paths ───
DATA_RAW_DIR       = os.path.join(PROJECT_ROOT, "data", "raw")
DATA_PROCESSED_DIR = os.path.join(PROJECT_ROOT, "data", "processed")
DATA_SYNTHETIC_DIR = os.path.join(PROJECT_ROOT, "data", "synthetic")
MODELS_DIR         = os.path.join(PROJECT_ROOT, "models")
LOGS_DIR           = os.path.join(PROJECT_ROOT, "logs")
OUTPUTS_DIR        = os.path.join(PROJECT_ROOT, "outputs")
CHECKPOINTS_DIR    = os.path.join(PROJECT_ROOT, "models", "checkpoints")

# ─── Class definitions ───
CLASS_NAMES   = ["glioma", "meningioma", "notumor", "pituitary"]
NUM_CLASSES   = len(CLASS_NAMES)
CLASS_TO_IDX  = {name: idx for idx, name in enumerate(CLASS_NAMES)}
IDX_TO_CLASS  = {idx: name for idx, name in enumerate(CLASS_NAMES)}

# ─── Image dimensions ───
GAN_IMG_SIZE        = 64
CLASSIFIER_IMG_SIZE = 160
IMG_CHANNELS        = 1  # grayscale

# ─── GAN hyperparameters ───
LATENT_DIM       = 128
GAN_EPOCHS       = 30
GAN_BATCH_SIZE   = 32
GAN_LR           = 1e-4
GAN_BETA1        = 0.5
GAN_BETA2        = 0.9
N_CRITIC         = 5       # discriminator updates per generator update
GP_LAMBDA        = 10.0    # gradient penalty coefficient

# ─── Curriculum Learning stages ───
# Maps (start_epoch, end_epoch) → list of class indices included
CURRICULUM_STAGES = {
    1: {"epoch_range": (0, 9),    "classes": ["notumor", "glioma"]},
    2: {"epoch_range": (10, 19),  "classes": ["notumor", "glioma", "pituitary"]},
    3: {"epoch_range": (20, 29),  "classes": ["notumor", "glioma", "pituitary", "meningioma"]},
}

def get_curriculum_classes(epoch: int) -> list:
    """Return the list of class names active at a given epoch."""
    for stage_info in CURRICULUM_STAGES.values():
        lo, hi = stage_info["epoch_range"]
        if lo <= epoch <= hi:
            return stage_info["classes"]
    # Default: all classes
    return CLASS_NAMES

def get_curriculum_stage(epoch: int) -> int:
    """Return the curriculum stage number (1, 2, or 3) for a given epoch."""
    for stage_num, stage_info in CURRICULUM_STAGES.items():
        lo, hi = stage_info["epoch_range"]
        if lo <= epoch <= hi:
            return stage_num
    return 3

# ─── Classifier hyperparameters ───
CLASSIFIER_EPOCHS     = 40
CLASSIFIER_BATCH_SIZE = 16
CLASSIFIER_LR         = 1e-4
FINE_TUNE_LAYERS      = 20   # unfreeze last N layers of MobileNetV2

# ─── Synthetic generation ───
SYNTHETIC_PER_CLASS = 500  # number of synthetic images to generate per class

# ─── Evaluation ───
FID_BATCH_SIZE = 50

# ─── Random seed ───
SEED = 42

# ─── Create directories ───
def ensure_dirs():
    """Create all required project directories."""
    for d in [DATA_RAW_DIR, DATA_PROCESSED_DIR, DATA_SYNTHETIC_DIR,
              MODELS_DIR, LOGS_DIR, OUTPUTS_DIR, CHECKPOINTS_DIR]:
        os.makedirs(d, exist_ok=True)

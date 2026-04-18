"""
Curriculum Learning: dynamically filter dataset based on training epoch.

Stage 1 (Easy)   — epochs   0–49:  No Tumor, Glioma
Stage 2 (Medium) — epochs  50–99:  + Pituitary
Stage 3 (Hard)   — epochs 100+:    + Meningioma (all classes)
"""
import numpy as np
from src.utils.config import (
    CLASS_TO_IDX, get_curriculum_classes, get_curriculum_stage
)


def get_curriculum_batch(X: np.ndarray, y: np.ndarray,
                         epoch: int) -> tuple:
    """
    Filter dataset to include only classes active in the current
    curriculum stage.

    Args:
        X: images array, shape (N, H, W, C)
        y: labels array, shape (N,)
        epoch: current training epoch

    Returns:
        X_filtered, y_filtered — subset of data for the active classes
    """
    active_classes = get_curriculum_classes(epoch)
    active_indices = [CLASS_TO_IDX[c] for c in active_classes]

    mask = np.isin(y, active_indices)
    X_filtered = X[mask]
    y_filtered = y[mask]

    # Re-map labels to contiguous range for the active subset
    label_map = {old: new for new, old in enumerate(sorted(active_indices))}
    y_remapped = np.array([label_map[lbl] for lbl in y_filtered], dtype=np.int32)

    return X_filtered, y_remapped, active_classes


def get_stage_info(epoch: int) -> dict:
    """Return information about the current curriculum stage."""
    stage = get_curriculum_stage(epoch)
    classes = get_curriculum_classes(epoch)
    return {
        "stage": stage,
        "classes": classes,
        "num_classes": len(classes),
        "class_indices": [CLASS_TO_IDX[c] for c in classes],
    }


def print_stage_transition(epoch: int, prev_epoch: int = None):
    """Print a message if the curriculum stage has changed."""
    current_stage = get_curriculum_stage(epoch)
    if prev_epoch is not None:
        prev_stage = get_curriculum_stage(prev_epoch)
        if current_stage == prev_stage:
            return  # no transition

    info = get_stage_info(epoch)
    print(f"\n{'='*60}")
    print(f"  CURRICULUM STAGE {info['stage']}  (Epoch {epoch})")
    print(f"  Active classes: {', '.join(info['classes'])}")
    print(f"  Number of classes: {info['num_classes']}")
    print(f"{'='*60}\n")

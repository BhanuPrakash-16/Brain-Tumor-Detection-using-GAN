"""
Data preprocessing pipeline:
  - Load images from raw dataset folders
  - Convert to grayscale, resize, normalise
  - Split into train/val (80/20 stratified)
  - Save as .npz for fast reloading
"""
import os
import numpy as np
from PIL import Image
from sklearn.model_selection import train_test_split
from tqdm import tqdm

from src.utils.config import (
    DATA_RAW_DIR, DATA_PROCESSED_DIR,
    CLASS_NAMES, CLASS_TO_IDX,
    GAN_IMG_SIZE, CLASSIFIER_IMG_SIZE, SEED
)


def load_raw_images(target_size: int) -> tuple:
    """
    Load images from data/raw/<class_name>/ folders.
    Returns:
        images: np.ndarray of shape (N, target_size, target_size, 1)
        labels: np.ndarray of shape (N,) with integer class indices
    """
    images, labels = [], []

    for class_name in CLASS_NAMES:
        class_dir = os.path.join(DATA_RAW_DIR, class_name)
        if not os.path.isdir(class_dir):
            print(f"[WARN] Class directory not found: {class_dir}")
            continue

        files = [f for f in os.listdir(class_dir)
                 if f.lower().endswith((".jpg", ".jpeg", ".png", ".bmp", ".tif"))]

        print(f"[INFO] Loading {len(files)} images for class '{class_name}'…")
        for fname in tqdm(files, desc=class_name, leave=False):
            fpath = os.path.join(class_dir, fname)
            try:
                img = Image.open(fpath).convert("L")  # grayscale
                img = img.resize((target_size, target_size), Image.LANCZOS)
                arr = np.array(img, dtype=np.float32)
                arr = np.expand_dims(arr, axis=-1)  # (H, W, 1)
                images.append(arr)
                labels.append(CLASS_TO_IDX[class_name])
            except Exception as e:
                print(f"[WARN] Skipping {fpath}: {e}")

    images = np.array(images, dtype=np.float32)
    labels = np.array(labels, dtype=np.int32)
    print(f"[INFO] Loaded {len(images)} images total (target_size={target_size})")
    return images, labels


def normalise_gan(images: np.ndarray) -> np.ndarray:
    """Normalise to [-1, 1] for GAN."""
    return (images / 127.5) - 1.0


def normalise_classifier(images: np.ndarray) -> np.ndarray:
    """Normalise to [0, 1] for classifier."""
    return images / 255.0


def preprocess_and_save():
    """
    Full preprocessing pipeline:
      1. Load raw images at both GAN and classifier sizes
      2. Normalise appropriately
      3. Stratified 80/20 train/val split
      4. Save as .npz files
    """
    os.makedirs(DATA_PROCESSED_DIR, exist_ok=True)

    # ── GAN data (64×64, [-1, 1]) ──
    print("\n" + "=" * 60)
    print("  PREPROCESSING GAN DATA (64×64)")
    print("=" * 60)
    gan_images, gan_labels = load_raw_images(GAN_IMG_SIZE)
    gan_images = normalise_gan(gan_images)

    X_train_g, X_val_g, y_train_g, y_val_g = train_test_split(
        gan_images, gan_labels, test_size=0.2,
        random_state=SEED, stratify=gan_labels
    )

    gan_path = os.path.join(DATA_PROCESSED_DIR, "gan_data.npz")
    np.savez_compressed(gan_path,
                        X_train=X_train_g, y_train=y_train_g,
                        X_val=X_val_g, y_val=y_val_g)
    print(f"[INFO] GAN data saved → {gan_path}")
    print(f"       Train: {X_train_g.shape}, Val: {X_val_g.shape}")

    # ── Classifier data (160×160, [0, 1]) ──
    print("\n" + "=" * 60)
    print("  PREPROCESSING CLASSIFIER DATA (160×160)")
    print("=" * 60)
    clf_images, clf_labels = load_raw_images(CLASSIFIER_IMG_SIZE)
    clf_images = normalise_classifier(clf_images)

    X_train_c, X_val_c, y_train_c, y_val_c = train_test_split(
        clf_images, clf_labels, test_size=0.2,
        random_state=SEED, stratify=clf_labels
    )

    clf_path = os.path.join(DATA_PROCESSED_DIR, "classifier_data.npz")
    np.savez_compressed(clf_path,
                        X_train=X_train_c, y_train=y_train_c,
                        X_val=X_val_c, y_val=y_val_c)
    print(f"[INFO] Classifier data saved → {clf_path}")
    print(f"       Train: {X_train_c.shape}, Val: {X_val_c.shape}")

    # ── Print class distribution ──
    print("\n[INFO] Class distribution (train):")
    for cls_name, cls_idx in CLASS_TO_IDX.items():
        count = np.sum(y_train_g == cls_idx)
        print(f"       {cls_name}: {count}")

    return {
        "gan": (X_train_g, y_train_g, X_val_g, y_val_g),
        "classifier": (X_train_c, y_train_c, X_val_c, y_val_c),
    }


def load_processed_data(data_type: str = "gan") -> tuple:
    """
    Load preprocessed data from .npz files.
    Args:
        data_type: 'gan' or 'classifier'
    Returns:
        (X_train, y_train, X_val, y_val)
    """
    filename = f"{data_type}_data.npz"
    path = os.path.join(DATA_PROCESSED_DIR, filename)

    if not os.path.exists(path):
        raise FileNotFoundError(
            f"Processed data not found at {path}. "
            "Run 'python main.py preprocess' first."
        )

    data = np.load(path)
    return data["X_train"], data["y_train"], data["X_val"], data["y_val"]


if __name__ == "__main__":
    preprocess_and_save()

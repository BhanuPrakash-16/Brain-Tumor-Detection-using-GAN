"""
FID (Fréchet Inception Distance) Score computation.
Uses InceptionV3 features to compare real vs generated image distributions.
Supports overall and per-class FID.
"""
import numpy as np
import tensorflow as tf
from tensorflow.keras.applications import InceptionV3
from scipy.linalg import sqrtm

from src.utils.config import CLASS_NAMES, CLASS_TO_IDX


def _get_inception_model():
    """Load InceptionV3 for feature extraction (pool_3 layer)."""
    model = InceptionV3(include_top=False, pooling="avg",
                        input_shape=(299, 299, 3), weights="imagenet")
    return model


def _preprocess_for_inception(images: np.ndarray) -> np.ndarray:
    """
    Preprocess images for InceptionV3:
      - Resize to 299×299
      - Convert grayscale → RGB
      - Scale to [0, 255] then apply inception preprocessing
    """
    processed = []
    for img in images:
        # Ensure values in [0, 1]
        if img.min() < 0:
            img = (img + 1.0) / 2.0  # from [-1,1] to [0,1]
        img = np.clip(img, 0, 1)

        # Resize to 299×299
        img_resized = tf.image.resize(img, (299, 299)).numpy()

        # Convert grayscale to RGB if needed
        if img_resized.shape[-1] == 1:
            img_resized = np.repeat(img_resized, 3, axis=-1)

        # Scale to [0, 255]
        img_resized = (img_resized * 255.0).astype(np.float32)

        processed.append(img_resized)

    processed = np.array(processed)
    # Apply inception preprocessing
    processed = tf.keras.applications.inception_v3.preprocess_input(processed)
    return processed


def _extract_features(model, images: np.ndarray,
                      batch_size: int = 32) -> np.ndarray:
    """Extract InceptionV3 features in batches."""
    features = []
    for i in range(0, len(images), batch_size):
        batch = images[i:i + batch_size]
        feats = model.predict(batch, verbose=0)
        features.append(feats)
    return np.concatenate(features, axis=0)


def compute_fid(real_features: np.ndarray,
                fake_features: np.ndarray) -> float:
    """
    Compute FID between two sets of features.
    FID = ||mu1 - mu2||^2 + Tr(C1 + C2 - 2*sqrt(C1*C2))
    """
    mu1 = np.mean(real_features, axis=0)
    mu2 = np.mean(fake_features, axis=0)
    sigma1 = np.cov(real_features, rowvar=False)
    sigma2 = np.cov(fake_features, rowvar=False)

    diff = mu1 - mu2
    diff_sq = diff.dot(diff)

    # Product of covariance matrices
    covmean, _ = sqrtm(sigma1.dot(sigma2), disp=False)

    # Handle numerical instability
    if np.iscomplexobj(covmean):
        covmean = covmean.real

    fid = diff_sq + np.trace(sigma1 + sigma2 - 2.0 * covmean)
    return float(fid)


def compute_fid_score(real_images: np.ndarray,
                      fake_images: np.ndarray,
                      batch_size: int = 32) -> float:
    """
    Compute overall FID score between real and generated images.

    Args:
        real_images: real images array (any normalisation)
        fake_images: generated images array (any normalisation)
        batch_size: batch size for feature extraction

    Returns:
        FID score (lower is better)
    """
    print("[INFO] Computing FID score…")
    inception = _get_inception_model()

    real_proc = _preprocess_for_inception(real_images)
    fake_proc = _preprocess_for_inception(fake_images)

    real_feats = _extract_features(inception, real_proc, batch_size)
    fake_feats = _extract_features(inception, fake_proc, batch_size)

    fid = compute_fid(real_feats, fake_feats)
    print(f"[INFO] Overall FID: {fid:.4f}")
    return fid


def compute_per_class_fid(real_images: np.ndarray,
                           real_labels: np.ndarray,
                           fake_images: np.ndarray,
                           fake_labels: np.ndarray,
                           batch_size: int = 32) -> dict:
    """
    Compute FID score separately for each tumour class.

    Returns:
        dict mapping class_name → FID score
    """
    print("[INFO] Computing per-class FID scores…")
    inception = _get_inception_model()

    fid_scores = {}
    for class_name in CLASS_NAMES:
        class_idx = CLASS_TO_IDX[class_name]

        real_mask = real_labels == class_idx
        fake_mask = fake_labels == class_idx

        real_cls = real_images[real_mask]
        fake_cls = fake_images[fake_mask]

        if len(real_cls) < 2 or len(fake_cls) < 2:
            print(f"  [WARN] Skipping {class_name}: insufficient samples "
                  f"(real={len(real_cls)}, fake={len(fake_cls)})")
            fid_scores[class_name] = float("nan")
            continue

        real_proc = _preprocess_for_inception(real_cls)
        fake_proc = _preprocess_for_inception(fake_cls)

        real_feats = _extract_features(inception, real_proc, batch_size)
        fake_feats = _extract_features(inception, fake_proc, batch_size)

        fid = compute_fid(real_feats, fake_feats)
        fid_scores[class_name] = fid
        print(f"  {class_name}: FID = {fid:.4f}")

    return fid_scores

"""
FS (Feature Similarity / Fréchet Segmentation) Score computation.
Uses classifier features to assess quality of generated images.
Similar to FID but uses the trained classifier as the feature extractor
instead of InceptionV3, making it more domain-specific.
"""
import numpy as np
import tensorflow as tf
from tensorflow.keras import Model
from scipy.linalg import sqrtm

from src.utils.config import CLASS_NAMES, CLASS_TO_IDX, CLASSIFIER_IMG_SIZE


def _get_feature_extractor(classifier: Model) -> Model:
    """
    Create a feature extractor from the classifier.
    Uses the output of the global average pooling layer.
    """
    # Find the global average pooling layer
    for layer in classifier.layers:
        if "global_avg_pool" in layer.name:
            feature_layer = layer
            break
    else:
        # Fallback: use second-to-last layer
        feature_layer = classifier.layers[-3]

    feature_model = Model(
        inputs=classifier.input,
        outputs=feature_layer.output,
        name="FeatureExtractor"
    )
    return feature_model


def _extract_features(model: Model, images: np.ndarray,
                      batch_size: int = 32) -> np.ndarray:
    """Extract features in batches."""
    features = []
    for i in range(0, len(images), batch_size):
        batch = images[i:i + batch_size]
        feats = model.predict(batch, verbose=0)
        features.append(feats)
    return np.concatenate(features, axis=0)


def _compute_frechet_distance(real_feats: np.ndarray,
                               fake_feats: np.ndarray) -> float:
    """Compute Fréchet distance between two feature distributions."""
    mu1 = np.mean(real_feats, axis=0)
    mu2 = np.mean(fake_feats, axis=0)
    sigma1 = np.cov(real_feats, rowvar=False)
    sigma2 = np.cov(fake_feats, rowvar=False)

    diff = mu1 - mu2
    diff_sq = diff.dot(diff)

    covmean, _ = sqrtm(sigma1.dot(sigma2), disp=False)
    if np.iscomplexobj(covmean):
        covmean = covmean.real

    fs = diff_sq + np.trace(sigma1 + sigma2 - 2.0 * covmean)
    return float(fs)


def compute_fs_score(real_images: np.ndarray,
                     fake_images: np.ndarray,
                     classifier: Model,
                     batch_size: int = 32) -> float:
    """
    Compute overall FS score using classifier features.

    Args:
        real_images: real images normalised to [0, 1]
        fake_images: generated images normalised to [0, 1]
        classifier: trained classifier model
        batch_size: batch size for feature extraction

    Returns:
        FS score (lower is better)
    """
    print("[INFO] Computing FS score…")
    feature_extractor = _get_feature_extractor(classifier)

    real_feats = _extract_features(feature_extractor, real_images, batch_size)
    fake_feats = _extract_features(feature_extractor, fake_images, batch_size)

    fs = _compute_frechet_distance(real_feats, fake_feats)
    print(f"[INFO] Overall FS: {fs:.4f}")
    return fs


def compute_per_class_fs(real_images: np.ndarray,
                          real_labels: np.ndarray,
                          fake_images: np.ndarray,
                          fake_labels: np.ndarray,
                          classifier: Model,
                          batch_size: int = 32) -> dict:
    """
    Compute FS score separately for each class.

    Returns:
        dict mapping class_name → FS score
    """
    print("[INFO] Computing per-class FS scores…")
    feature_extractor = _get_feature_extractor(classifier)

    fs_scores = {}
    for class_name in CLASS_NAMES:
        class_idx = CLASS_TO_IDX[class_name]

        real_mask = real_labels == class_idx
        fake_mask = fake_labels == class_idx

        real_cls = real_images[real_mask]
        fake_cls = fake_images[fake_mask]

        if len(real_cls) < 2 or len(fake_cls) < 2:
            print(f"  [WARN] Skipping {class_name}: insufficient samples")
            fs_scores[class_name] = float("nan")
            continue

        real_feats = _extract_features(feature_extractor, real_cls, batch_size)
        fake_feats = _extract_features(feature_extractor, fake_cls, batch_size)

        fs = _compute_frechet_distance(real_feats, fake_feats)
        fs_scores[class_name] = fs
        print(f"  {class_name}: FS = {fs:.4f}")

    return fs_scores

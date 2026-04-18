"""
Classifier training: baseline (real only) and augmented (real + synthetic).
Includes callbacks for checkpointing, early stopping, and LR reduction.
"""
import os
import csv
import numpy as np
import tensorflow as tf
from tensorflow.keras.callbacks import (
    ModelCheckpoint, EarlyStopping, ReduceLROnPlateau, CSVLogger
)
from tensorflow.keras.utils import to_categorical

from src.utils.config import (
    CLASSIFIER_EPOCHS, CLASSIFIER_BATCH_SIZE, CLASSIFIER_LR,
    NUM_CLASSES, MODELS_DIR, LOGS_DIR, OUTPUTS_DIR
)
from src.utils.helpers import set_seed, plot_loss_curves, safe_save_model
from src.classifier.model import build_classifier


def prepare_data(X, y, num_classes=NUM_CLASSES):
    """Convert labels to one-hot and ensure correct dtypes."""
    y_onehot = to_categorical(y, num_classes=num_classes)
    return X.astype(np.float32), y_onehot.astype(np.float32)


def get_callbacks(model_name: str, logs_dir: str, models_dir: str):
    """Create standard training callbacks."""
    callbacks = [
        ModelCheckpoint(
            filepath=os.path.join(models_dir, f"{model_name}_best.keras"),
            monitor="val_accuracy",
            save_best_only=True,
            mode="max",
            verbose=1
        ),
        EarlyStopping(
            monitor="val_loss",
            patience=10,
            restore_best_weights=True,
            verbose=1
        ),
        ReduceLROnPlateau(
            monitor="val_loss",
            factor=0.5,
            patience=5,
            min_lr=1e-7,
            verbose=1
        ),
        CSVLogger(
            os.path.join(logs_dir, f"{model_name}_training_log.csv"),
            append=False
        ),
    ]
    return callbacks


def train_single_classifier(X_train, y_train, X_val, y_val,
                             model_name: str,
                             epochs: int = None,
                             batch_size: int = None,
                             subset_fraction: float = 0.2):
    """
    Train a single classifier model.

    Args:
        X_train, y_train: training data
        X_val, y_val: validation data
        model_name: identifier
        epochs: training epochs
        batch_size: training batch size
        subset_fraction: fraction of data to use (for speed)
    """
    epochs = epochs or CLASSIFIER_EPOCHS
    batch_size = batch_size or CLASSIFIER_BATCH_SIZE

    set_seed()

    # ── Subset for speed ──
    if subset_fraction < 1.0:
        indices = np.random.choice(len(X_train), int(len(X_train) * subset_fraction), replace=False)
        X_train = X_train[indices]
        y_train = y_train[indices]
        print(f"[INFO] Subsampled {model_name} data to {len(X_train)} samples for speed.")

    os.makedirs(MODELS_DIR, exist_ok=True)
    os.makedirs(LOGS_DIR, exist_ok=True)
    os.makedirs(OUTPUTS_DIR, exist_ok=True)

    # ── Prepare data ──
    X_train_prep, y_train_prep = prepare_data(X_train, y_train)
    X_val_prep, y_val_prep = prepare_data(X_val, y_val)

    print(f"\n{'='*60}")
    print(f"  TRAINING: {model_name}")
    print(f"  Train samples: {len(X_train_prep)}")
    print(f"  Val samples: {len(X_val_prep)}")
    print(f"  Epochs: {epochs}, Batch: {batch_size}")
    print(f"{'='*60}\n")

    # ── Build & compile model ──
    model = build_classifier()
    model.compile(
        optimizer=tf.keras.optimizers.Adam(learning_rate=CLASSIFIER_LR),
        loss="categorical_crossentropy",
        metrics=["accuracy"]
    )

    # ── Callbacks ──
    callbacks = get_callbacks(model_name, LOGS_DIR, MODELS_DIR)

    # ── Train ──
    history = model.fit(
        X_train_prep, y_train_prep,
        validation_data=(X_val_prep, y_val_prep),
        epochs=epochs,
        batch_size=batch_size,
        callbacks=callbacks,
        verbose=1
    )

    # ── Save final model ──
    final_path = os.path.join(MODELS_DIR, f"{model_name}.keras")
    safe_save_model(model, final_path)

    # ── Plot loss curves ──
    losses = {
        "Train Loss": history.history["loss"],
        "Val Loss": history.history["val_loss"],
    }
    plot_loss_curves(
        losses,
        save_path=os.path.join(OUTPUTS_DIR, f"{model_name}_loss_curves.png"),
        title=f"{model_name} — Training Loss"
    )

    acc_curves = {
        "Train Accuracy": history.history["accuracy"],
        "Val Accuracy": history.history["val_accuracy"],
    }
    plot_loss_curves(
        acc_curves,
        save_path=os.path.join(OUTPUTS_DIR, f"{model_name}_accuracy_curves.png"),
        title=f"{model_name} — Accuracy"
    )

    return model, history


def train_baseline_and_augmented(X_train_real, y_train_real,
                                  X_val, y_val,
                                  X_synthetic=None, y_synthetic=None,
                                  epochs=None, batch_size=None):
    """
    Train both baseline and augmented classifiers.

    Args:
        X_train_real, y_train_real: real training data
        X_val, y_val: validation data
        X_synthetic, y_synthetic: synthetic augmentation data
        epochs, batch_size: optional overrides

    Returns:
        dict with 'baseline' and 'augmented' models and histories
    """
    # ── Baseline: real data only ──
    print("\n" + "#" * 60)
    print("  PHASE 1: BASELINE CLASSIFIER (Real Data Only)")
    print("#" * 60)

    baseline_model, baseline_hist = train_single_classifier(
        X_train_real, y_train_real, X_val, y_val,
        model_name="classifier_baseline",
        epochs=epochs, batch_size=batch_size
    )

    results = {
        "baseline": {"model": baseline_model, "history": baseline_hist}
    }

    # ── Augmented: real + synthetic ──
    if X_synthetic is not None and y_synthetic is not None:
        print("\n" + "#" * 60)
        print("  PHASE 2: AUGMENTED CLASSIFIER (Real + Synthetic Data)")
        print("#" * 60)

        X_aug = np.concatenate([X_train_real, X_synthetic], axis=0)
        y_aug = np.concatenate([y_train_real, y_synthetic], axis=0)

        # Shuffle
        perm = np.random.permutation(len(X_aug))
        X_aug = X_aug[perm]
        y_aug = y_aug[perm]

        print(f"[INFO] Augmented dataset: {len(X_aug)} samples "
              f"({len(X_train_real)} real + {len(X_synthetic)} synthetic)")

        aug_model, aug_hist = train_single_classifier(
            X_aug, y_aug, X_val, y_val,
            model_name="classifier_augmented",
            epochs=epochs, batch_size=batch_size
        )

        results["augmented"] = {"model": aug_model, "history": aug_hist}

    return results

"""
Common helper utilities: seeding, plotting, model saving, and visualisation.
"""
import os
import numpy as np
import matplotlib
matplotlib.use("Agg")  # non-interactive backend
import matplotlib.pyplot as plt
import tensorflow as tf


def set_seed(seed: int = 42):
    """Set random seeds for reproducibility."""
    np.random.seed(seed)
    tf.random.set_seed(seed)
    os.environ["PYTHONHASHSEED"] = str(seed)


def plot_loss_curves(losses: dict, save_path: str, title: str = "Training Loss"):
    """
    Plot loss curves from a dictionary of {label: [values]}.
    Saves the figure to save_path.
    """
    plt.figure(figsize=(10, 5))
    for label, values in losses.items():
        plt.plot(values, label=label, linewidth=1.5)
    plt.title(title, fontsize=14)
    plt.xlabel("Epoch")
    plt.ylabel("Loss")
    plt.legend()
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(save_path, dpi=150)
    plt.close()
    print(f"[INFO] Loss curves saved → {save_path}")


def plot_image_grid(images: np.ndarray, rows: int, cols: int,
                    save_path: str, title: str = "Generated Images"):
    """
    Plot a grid of images. Images expected in [-1, 1] range.
    """
    images = (images + 1.0) / 2.0  # rescale to [0, 1]
    images = np.clip(images, 0, 1)

    fig, axes = plt.subplots(rows, cols, figsize=(cols * 1.8, rows * 1.8))
    fig.suptitle(title, fontsize=14, fontweight="bold")

    idx = 0
    for r in range(rows):
        for c in range(cols):
            ax = axes[r, c] if rows > 1 else axes[c]
            if idx < len(images):
                img = images[idx].squeeze()
                ax.imshow(img, cmap="gray")
            ax.axis("off")
            idx += 1

    plt.tight_layout()
    plt.savefig(save_path, dpi=150)
    plt.close()
    print(f"[INFO] Image grid saved → {save_path}")


def plot_confusion_matrix(cm, class_names: list, save_path: str,
                          title: str = "Confusion Matrix"):
    """Plot and save a confusion matrix."""
    fig, ax = plt.subplots(figsize=(8, 6))
    im = ax.imshow(cm, interpolation="nearest", cmap=plt.cm.Blues)
    ax.figure.colorbar(im, ax=ax)

    ax.set(xticks=np.arange(cm.shape[1]),
           yticks=np.arange(cm.shape[0]),
           xticklabels=class_names,
           yticklabels=class_names,
           title=title,
           ylabel="True Label",
           xlabel="Predicted Label")

    plt.setp(ax.get_xticklabels(), rotation=45, ha="right")

    # Annotate cells
    thresh = cm.max() / 2.0
    for i in range(cm.shape[0]):
        for j in range(cm.shape[1]):
            ax.text(j, i, format(cm[i, j], "d"),
                    ha="center", va="center",
                    color="white" if cm[i, j] > thresh else "black")

    plt.tight_layout()
    plt.savefig(save_path, dpi=150)
    plt.close()
    print(f"[INFO] Confusion matrix saved → {save_path}")


def plot_accuracy_comparison(baseline_acc: float, augmented_acc: float,
                             save_path: str):
    """Bar chart comparing baseline vs augmented accuracy."""
    labels = ["Baseline\n(Real Only)", "Augmented\n(Real + Synthetic)"]
    values = [baseline_acc, augmented_acc]
    colors = ["#e74c3c", "#2ecc71"]

    fig, ax = plt.subplots(figsize=(6, 5))
    bars = ax.bar(labels, values, color=colors, width=0.5, edgecolor="black")
    for bar, val in zip(bars, values):
        ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.5,
                f"{val:.2f}%", ha="center", va="bottom", fontsize=13, fontweight="bold")

    ax.set_ylabel("Accuracy (%)", fontsize=12)
    ax.set_title("Classifier Accuracy Comparison", fontsize=14, fontweight="bold")
    ax.set_ylim(0, 105)
    ax.grid(axis="y", alpha=0.3)
    plt.tight_layout()
    plt.savefig(save_path, dpi=150)
    plt.close()
    print(f"[INFO] Accuracy comparison saved → {save_path}")


def safe_save_model(model, path: str):
    """Save a Keras model with error handling."""
    try:
        model.save(path)
        print(f"[INFO] Model saved → {path}")
    except Exception as e:
        print(f"[WARN] Failed to save model to {path}: {e}")
        alt_path = path.replace(".keras", ".weights.h5")
        model.save_weights(alt_path)
        print(f"[INFO] Weights saved instead → {alt_path}")

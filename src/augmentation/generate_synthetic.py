"""
Synthetic image generation using the trained conditional GAN.
Generates images per class and optionally resizes for classifier input.
"""
import os
import numpy as np
import tensorflow as tf
from PIL import Image

from src.utils.config import (
    LATENT_DIM, NUM_CLASSES, CLASS_NAMES,
    DATA_SYNTHETIC_DIR, MODELS_DIR,
    CLASSIFIER_IMG_SIZE, SYNTHETIC_PER_CLASS
)


def generate_synthetic_images(generator=None,
                               generator_path: str = None,
                               num_per_class: int = None,
                               output_size: int = None,
                               save_dir: str = None,
                               save_files: bool = True) -> tuple:
    """
    Generate synthetic MRI images for all classes.

    Args:
        generator: Keras generator model (or None to load from path)
        generator_path: path to saved generator .keras file
        num_per_class: number of images per class
        output_size: target image size (for classifier input)
        save_dir: directory to save generated images
        save_files: whether to save individual image files

    Returns:
        (images, labels) — numpy arrays of generated data
    """
    num_per_class = num_per_class or SYNTHETIC_PER_CLASS
    output_size = output_size or CLASSIFIER_IMG_SIZE
    save_dir = save_dir or DATA_SYNTHETIC_DIR

    # Load generator if not provided
    if generator is None:
        if generator_path is None:
            generator_path = os.path.join(MODELS_DIR, "generator_stage3.keras")
        print(f"[INFO] Loading generator from {generator_path}")
        generator = tf.keras.models.load_model(generator_path)

    all_images = []
    all_labels = []

    for class_idx, class_name in enumerate(CLASS_NAMES):
        print(f"[INFO] Generating {num_per_class} images for class '{class_name}'…")
        class_dir = os.path.join(save_dir, class_name)
        os.makedirs(class_dir, exist_ok=True)

        # Generate in batches of 64
        batch_size = 64
        class_images = []

        for start in range(0, num_per_class, batch_size):
            end = min(start + batch_size, num_per_class)
            n = end - start

            noise = tf.random.normal([n, LATENT_DIM])
            labels = tf.constant(np.full((n, 1), class_idx, dtype=np.int32))

            generated = generator([noise, labels], training=False).numpy()
            class_images.append(generated)

        class_images = np.concatenate(class_images, axis=0)[:num_per_class]

        # Rescale from [-1, 1] to [0, 255]
        images_uint8 = ((class_images + 1.0) * 127.5).clip(0, 255).astype(np.uint8)

        # Resize to classifier input size and normalise to [0, 1]
        resized = []
        for i, img in enumerate(images_uint8):
            pil_img = Image.fromarray(img.squeeze(), mode="L")
            pil_img = pil_img.resize((output_size, output_size), Image.LANCZOS)

            if save_files:
                pil_img.save(os.path.join(class_dir, f"{class_name}_{i:04d}.png"))

            arr = np.array(pil_img, dtype=np.float32) / 255.0
            resized.append(np.expand_dims(arr, axis=-1))

        resized = np.array(resized)
        labels_arr = np.full(num_per_class, class_idx, dtype=np.int32)

        all_images.append(resized)
        all_labels.append(labels_arr)

    all_images = np.concatenate(all_images, axis=0)
    all_labels = np.concatenate(all_labels, axis=0)

    print(f"\n[INFO] Generated {len(all_images)} total synthetic images")
    print(f"       Shape: {all_images.shape}, Range: [{all_images.min():.3f}, {all_images.max():.3f}]")
    if save_files:
        print(f"       Saved to: {save_dir}")

    return all_images, all_labels


if __name__ == "__main__":
    generate_synthetic_images()

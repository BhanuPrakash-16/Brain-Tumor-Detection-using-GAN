"""
MobileNetV2-based classifier for brain tumour classification.
Grayscale → 3-channel conversion, fine-tuning last N layers.
"""
import tensorflow as tf
from tensorflow.keras import layers, Model
from tensorflow.keras.applications import MobileNetV2

from src.utils.config import CLASSIFIER_IMG_SIZE, NUM_CLASSES, FINE_TUNE_LAYERS


def build_classifier(input_shape: tuple = None,
                     num_classes: int = None,
                     fine_tune_layers: int = None) -> Model:
    """
    Build a MobileNetV2-based classifier.

    Architecture:
        Input (H, W, 1) → repeat to 3 channels → MobileNetV2 backbone
        → GlobalAveragePooling → Dense(256) + Dropout → Dense(num_classes, softmax)

    Args:
        input_shape: input image shape, default (CLASSIFIER_IMG_SIZE, CLASSIFIER_IMG_SIZE, 1)
        num_classes: number of output classes
        fine_tune_layers: number of backbone layers to unfreeze

    Returns:
        Compiled Keras Model
    """
    input_shape = input_shape or (CLASSIFIER_IMG_SIZE, CLASSIFIER_IMG_SIZE, 1)
    num_classes = num_classes or NUM_CLASSES
    fine_tune_layers = fine_tune_layers or FINE_TUNE_LAYERS

    # ── Input ──
    inputs = layers.Input(shape=input_shape, name="grayscale_input")

    # ── Convert grayscale → 3 channels ──
    x = layers.Lambda(
        lambda img: tf.repeat(img, 3, axis=-1),
        name="to_rgb"
    )(inputs)

    # ── Resize to MobileNetV2 expected minimum (96×96+) ──
    # Our 160×160 input is fine for MobileNetV2

    # ── MobileNetV2 backbone ──
    base_model = MobileNetV2(
        input_shape=(input_shape[0], input_shape[1], 3),
        include_top=False,
        weights="imagenet"
    )

    # Freeze all layers initially
    for layer in base_model.layers:
        layer.trainable = False

    # Unfreeze last N layers for fine-tuning
    for layer in base_model.layers[-fine_tune_layers:]:
        layer.trainable = True

    x = base_model(x, training=False)

    # ── Classification head ──
    x = layers.GlobalAveragePooling2D(name="global_avg_pool")(x)
    x = layers.Dense(256, activation="relu", name="dense_256")(x)
    x = layers.Dropout(0.4, name="dropout")(x)
    outputs = layers.Dense(num_classes, activation="softmax", name="predictions")(x)

    model = Model(inputs=inputs, outputs=outputs, name="BrainTumour_Classifier")
    return model


if __name__ == "__main__":
    model = build_classifier()
    model.summary()

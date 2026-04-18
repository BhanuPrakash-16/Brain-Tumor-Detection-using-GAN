"""
Grad-CAM (Gradient-weighted Class Activation Mapping) for explainability.
Highlights regions of MRI images that most influence the classifier's prediction.
"""
import numpy as np
import tensorflow as tf
import cv2


def get_gradcam_heatmap(model, image: np.ndarray,
                         pred_class: int = None,
                         last_conv_layer_name: str = None) -> np.ndarray:
    """
    Generate Grad-CAM heatmap for a given image and model.

    Args:
        model: trained classifier model
        image: single image, shape (H, W, 1), normalised [0, 1]
        pred_class: class index to explain (None = use predicted class)
        last_conv_layer_name: name of the last conv layer to use

    Returns:
        heatmap: numpy array of shape (H, W), values in [0, 1]
    """
    # ── Find last conv layer if not specified ──
    if last_conv_layer_name is None:
        # Search through the model's layers for the last Conv2D
        for layer in reversed(model.layers):
            if hasattr(layer, "layers"):
                # This is the MobileNetV2 base model
                for sub_layer in reversed(layer.layers):
                    if isinstance(sub_layer, tf.keras.layers.Conv2D):
                        last_conv_layer_name = sub_layer.name
                        # Need to use the base model for this
                        base_model = layer
                        break
                if last_conv_layer_name:
                    break

    if last_conv_layer_name is None:
        raise ValueError("Could not find a Conv2D layer in the model.")

    # ── Create gradient model ──
    # Build a model that maps from input to (last_conv_output, predictions)
    img_input = model.input

    # Get the base model layer
    base_model = None
    for layer in model.layers:
        if hasattr(layer, "layers"):
            base_model = layer
            break

    if base_model is None:
        raise ValueError("Could not find base model with sub-layers.")

    # Create a sub-model to get the conv layer output
    conv_output_model = tf.keras.Model(
        inputs=base_model.input,
        outputs=base_model.get_layer(last_conv_layer_name).output
    )

    # ── Compute gradients ──
    img_tensor = tf.expand_dims(tf.constant(image, dtype=tf.float32), 0)

    with tf.GradientTape() as tape:
        # Forward pass through the full model step-by-step
        # First, the Lambda layer converts grayscale to RGB
        x = tf.repeat(img_tensor, 3, axis=-1)
        tape.watch(x)

        # Get conv output from base model
        conv_output = conv_output_model(x, training=False)
        tape.watch(conv_output)

        # Continue forward pass through the rest
        # Re-run through full model to get predictions
        predictions = model(img_tensor, training=False)

        if pred_class is None:
            pred_class = tf.argmax(predictions[0]).numpy()

        class_output = predictions[:, pred_class]

    # ── Compute gradients of predicted class w.r.t. conv output ──
    grads = tape.gradient(class_output, conv_output)

    if grads is None:
        # Fallback: simpler gradient computation
        return _gradcam_fallback(model, image, pred_class)

    # ── Pool gradients (global average) ──
    pooled_grads = tf.reduce_mean(grads, axis=(0, 1, 2))

    # ── Weight conv output by pooled gradients ──
    conv_output = conv_output[0]
    heatmap = tf.reduce_sum(conv_output * pooled_grads, axis=-1)

    # ── ReLU + normalise ──
    heatmap = tf.nn.relu(heatmap)
    heatmap = heatmap / (tf.reduce_max(heatmap) + 1e-8)

    return heatmap.numpy()


def _gradcam_fallback(model, image, pred_class):
    """
    Fallback Grad-CAM using GradientTape on the full model.
    Simpler approach that works when layer-level gradients fail.
    """
    img_tensor = tf.expand_dims(tf.constant(image, dtype=tf.float32), 0)

    with tf.GradientTape() as tape:
        tape.watch(img_tensor)
        predictions = model(img_tensor, training=False)
        class_output = predictions[:, pred_class]

    grads = tape.gradient(class_output, img_tensor)
    if grads is None:
        # Return a uniform heatmap if all else fails
        h, w = image.shape[:2]
        return np.ones((h, w), dtype=np.float32) * 0.5

    # Create heatmap from input gradients
    heatmap = tf.reduce_sum(tf.abs(grads[0]), axis=-1).numpy()
    heatmap = (heatmap - heatmap.min()) / (heatmap.max() - heatmap.min() + 1e-8)
    return heatmap


def overlay_heatmap(image: np.ndarray, heatmap: np.ndarray,
                    alpha: float = 0.4) -> np.ndarray:
    """
    Overlay Grad-CAM heatmap on the original image.

    Args:
        image: original image (H, W, 1) normalised [0, 1]
        heatmap: Grad-CAM heatmap (h, w) normalised [0, 1]
        alpha: overlay transparency

    Returns:
        overlay: RGB image (H, W, 3) with heatmap overlay, uint8
    """
    h, w = image.shape[:2]

    # Resize heatmap to image size
    heatmap_resized = cv2.resize(heatmap, (w, h))

    # Convert heatmap to color
    heatmap_uint8 = np.uint8(255 * heatmap_resized)
    heatmap_color = cv2.applyColorMap(heatmap_uint8, cv2.COLORMAP_JET)
    heatmap_color = cv2.cvtColor(heatmap_color, cv2.COLOR_BGR2RGB)

    # Convert image to RGB uint8
    if image.ndim == 3 and image.shape[-1] == 1:
        image_gray = image.squeeze()
    else:
        image_gray = image

    image_uint8 = np.uint8(255 * np.clip(image_gray, 0, 1))
    image_rgb = cv2.cvtColor(image_uint8, cv2.COLOR_GRAY2RGB)

    # Overlay
    overlay = cv2.addWeighted(image_rgb, 1 - alpha, heatmap_color, alpha, 0)
    return overlay


def generate_gradcam_visualization(model, image: np.ndarray,
                                    true_label: str = None) -> tuple:
    """
    Generate a complete Grad-CAM visualization.

    Args:
        model: trained classifier
        image: single image (H, W, 1), normalised [0, 1]
        true_label: optional true class name

    Returns:
        (overlay, pred_class_idx, pred_confidence, heatmap)
    """
    from src.utils.config import IDX_TO_CLASS

    # Get prediction
    img_batch = np.expand_dims(image, 0)
    predictions = model.predict(img_batch, verbose=0)
    pred_class = np.argmax(predictions[0])
    confidence = predictions[0][pred_class] * 100

    # Generate heatmap
    heatmap = get_gradcam_heatmap(model, image, pred_class)

    # Create overlay
    overlay = overlay_heatmap(image, heatmap)

    pred_name = IDX_TO_CLASS.get(pred_class, f"Class_{pred_class}")
    print(f"[INFO] Prediction: {pred_name} ({confidence:.1f}%)")
    if true_label:
        print(f"       True label: {true_label}")

    return overlay, pred_class, confidence, heatmap

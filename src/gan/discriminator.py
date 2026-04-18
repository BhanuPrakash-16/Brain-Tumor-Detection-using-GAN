"""
Conditional Discriminator (Critic) for Brain Tumour WGAN-GP.

Input:  64×64×1 image + class label
Output: real/fake score (linear, no sigmoid — required for WGAN)
"""
import tensorflow as tf
from tensorflow.keras import layers, Model


def build_discriminator(img_shape: tuple = (64, 64, 1),
                        num_classes: int = 4,
                        embed_dim: int = 64) -> Model:
    """
    Build a conditional discriminator / critic.

    Architecture:
        image input + spatially-tiled label embedding
        → Conv2D blocks (64→128→256→512) with LeakyReLU + dropout
        → Flatten → Dense(1) linear output

    Args:
        img_shape: shape of input images
        num_classes: number of tumour classes
        embed_dim: dimension of the label embedding

    Returns:
        Keras Model with inputs [image, label] and output [score]
    """
    # ── Image input ──
    img_input = layers.Input(shape=img_shape, name="image_input")

    # ── Label input + embedding → spatial tile ──
    label_input = layers.Input(shape=(1,), dtype=tf.int32, name="label_input")
    label_embed = layers.Embedding(
        input_dim=num_classes, output_dim=img_shape[0] * img_shape[1],
        name="label_embedding"
    )(label_input)
    label_embed = layers.Flatten()(label_embed)
    label_embed = layers.Reshape((img_shape[0], img_shape[1], 1))(label_embed)

    # ── Concatenate image + label map → (64, 64, 2) ──
    merged = layers.Concatenate()([img_input, label_embed])

    # ── Conv block 1: → 32×32 ──
    x = layers.Conv2D(64, kernel_size=4, strides=2, padding="same")(merged)
    x = layers.LeakyReLU(0.2)(x)
    x = layers.Dropout(0.3)(x)

    # ── Conv block 2: → 16×16 ──
    x = layers.Conv2D(128, kernel_size=4, strides=2, padding="same")(x)
    x = layers.LeakyReLU(0.2)(x)
    x = layers.Dropout(0.3)(x)

    # ── Conv block 3: → 8×8 ──
    x = layers.Conv2D(256, kernel_size=4, strides=2, padding="same")(x)
    x = layers.LeakyReLU(0.2)(x)
    x = layers.Dropout(0.3)(x)

    # ── Conv block 4: → 4×4 ──
    x = layers.Conv2D(512, kernel_size=4, strides=2, padding="same")(x)
    x = layers.LeakyReLU(0.2)(x)
    x = layers.Dropout(0.3)(x)

    # ── Output: linear score (no sigmoid for WGAN) ──
    x = layers.Flatten()(x)
    output = layers.Dense(1, name="critic_score")(x)

    model = Model(inputs=[img_input, label_input], outputs=output,
                  name="Discriminator")
    return model


if __name__ == "__main__":
    disc = build_discriminator()
    disc.summary()

"""
Conditional Generator for Brain Tumour GAN.

Input:  noise vector (latent_dim) + class label embedding
Output: 64×64×1 grayscale MRI image in [-1, 1]
"""
import tensorflow as tf
from tensorflow.keras import layers, Model


def build_generator(latent_dim: int = 128,
                    num_classes: int = 4,
                    embed_dim: int = 64) -> Model:
    """
    Build a conditional generator.

    Architecture:
        noise + label_embedding → Dense(8*8*256) → Reshape(8,8,256)
        → Conv2DTranspose blocks (256→128→64→32) with upsampling
        → Conv2DTranspose(1) with tanh → 64×64×1 output

    Args:
        latent_dim: dimension of the noise vector
        num_classes: number of tumour classes
        embed_dim: dimension of the label embedding

    Returns:
        Keras Model with inputs [noise, label] and output [image]
    """
    # ── Noise input ──
    noise_input = layers.Input(shape=(latent_dim,), name="noise_input")

    # ── Label input + embedding ──
    label_input = layers.Input(shape=(1,), dtype=tf.int32, name="label_input")
    label_embed = layers.Embedding(
        input_dim=num_classes, output_dim=embed_dim, name="label_embedding"
    )(label_input)
    label_embed = layers.Flatten()(label_embed)

    # ── Concatenate noise + label ──
    merged = layers.Concatenate()([noise_input, label_embed])

    # ── Dense → Reshape to 8×8×256 ──
    x = layers.Dense(8 * 8 * 256, use_bias=False)(merged)
    x = layers.BatchNormalization()(x)
    x = layers.ReLU()(x)
    x = layers.Reshape((8, 8, 256))(x)

    # ── Upsample 8→16 ──
    x = layers.Conv2DTranspose(128, kernel_size=4, strides=2,
                                padding="same", use_bias=False)(x)
    x = layers.BatchNormalization()(x)
    x = layers.ReLU()(x)

    # ── Upsample 16→32 ──
    x = layers.Conv2DTranspose(64, kernel_size=4, strides=2,
                                padding="same", use_bias=False)(x)
    x = layers.BatchNormalization()(x)
    x = layers.ReLU()(x)

    # ── Upsample 32→64 ──
    x = layers.Conv2DTranspose(32, kernel_size=4, strides=2,
                                padding="same", use_bias=False)(x)
    x = layers.BatchNormalization()(x)
    x = layers.ReLU()(x)

    # ── Output: 64×64×1 ──
    output = layers.Conv2DTranspose(1, kernel_size=4, strides=1,
                                     padding="same", activation="tanh",
                                     name="generated_image")(x)

    model = Model(inputs=[noise_input, label_input], outputs=output,
                  name="Generator")
    return model


if __name__ == "__main__":
    gen = build_generator()
    gen.summary()

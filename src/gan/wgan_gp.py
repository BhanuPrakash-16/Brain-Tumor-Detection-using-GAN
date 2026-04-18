"""
WGAN-GP training logic: Wasserstein loss + gradient penalty.
Implements the training step for critic and generator.
"""
import tensorflow as tf
from src.utils.config import GP_LAMBDA, N_CRITIC


@tf.function
def gradient_penalty(discriminator, real_images, fake_images, labels, batch_size):
    """
    Compute gradient penalty for WGAN-GP.
    Interpolates between real and fake images, then penalises
    discriminator gradients that deviate from unit norm.
    """
    alpha = tf.random.uniform([batch_size, 1, 1, 1], 0.0, 1.0)
    interpolated = alpha * real_images + (1 - alpha) * fake_images

    with tf.GradientTape() as tape:
        tape.watch(interpolated)
        pred = discriminator([interpolated, labels], training=True)

    grads = tape.gradient(pred, interpolated)
    grad_norm = tf.sqrt(tf.reduce_sum(tf.square(grads), axis=[1, 2, 3]) + 1e-8)
    penalty = tf.reduce_mean(tf.square(grad_norm - 1.0))
    return penalty


@tf.function
def train_discriminator_step(generator, discriminator, real_images, labels,
                              batch_size, latent_dim, disc_optimizer):
    """
    Single discriminator (critic) training step.
    Returns critic loss value.
    """
    noise = tf.random.normal([batch_size, latent_dim])

    with tf.GradientTape() as tape:
        fake_images = generator([noise, labels], training=True)

        real_output = discriminator([real_images, labels], training=True)
        fake_output = discriminator([fake_images, labels], training=True)

        # Wasserstein loss
        d_loss = tf.reduce_mean(fake_output) - tf.reduce_mean(real_output)

        # Gradient penalty
        gp = gradient_penalty(discriminator, real_images, fake_images,
                              labels, batch_size)
        d_loss_total = d_loss + GP_LAMBDA * gp

    d_grads = tape.gradient(d_loss_total, discriminator.trainable_variables)
    disc_optimizer.apply_gradients(
        zip(d_grads, discriminator.trainable_variables)
    )

    return d_loss_total, d_loss, gp


@tf.function
def train_generator_step(generator, discriminator, labels,
                          batch_size, latent_dim, gen_optimizer):
    """
    Single generator training step.
    Returns generator loss value.
    """
    noise = tf.random.normal([batch_size, latent_dim])

    with tf.GradientTape() as tape:
        fake_images = generator([noise, labels], training=True)
        fake_output = discriminator([fake_images, labels], training=True)

        # Generator wants discriminator to output high values for fakes
        g_loss = -tf.reduce_mean(fake_output)

    g_grads = tape.gradient(g_loss, generator.trainable_variables)
    gen_optimizer.apply_gradients(
        zip(g_grads, generator.trainable_variables)
    )

    return g_loss

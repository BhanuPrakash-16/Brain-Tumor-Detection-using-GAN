"""
GAN Training Orchestrator:
  - Curriculum-based training across 3 stages
  - WGAN-GP training loop
  - Checkpointing, loss logging, sample image generation
  - Model collapse detection and LR scheduling
"""
import os
import csv
import numpy as np
import tensorflow as tf
from tqdm import tqdm

from src.utils.config import (
    LATENT_DIM, GAN_EPOCHS, GAN_BATCH_SIZE, GAN_LR, GAN_BETA1, GAN_BETA2,
    N_CRITIC, NUM_CLASSES, MODELS_DIR, LOGS_DIR, OUTPUTS_DIR,
    CHECKPOINTS_DIR, get_curriculum_stage
)
from src.utils.helpers import set_seed, plot_loss_curves, plot_image_grid, safe_save_model
from src.gan.generator import build_generator
from src.gan.discriminator import build_discriminator
from src.gan.wgan_gp import train_discriminator_step, train_generator_step
from src.data.curriculum import get_curriculum_batch, print_stage_transition


def generate_and_save_images(generator, epoch, num_classes, save_dir):
    """Generate a grid of sample images and save."""
    n_per_class = 4
    noise = tf.random.normal([n_per_class * num_classes, LATENT_DIM])
    labels = np.repeat(np.arange(num_classes), n_per_class).astype(np.int32)
    labels_tf = tf.constant(labels.reshape(-1, 1))

    generated = generator([noise, labels_tf], training=False).numpy()

    save_path = os.path.join(save_dir, f"samples_epoch_{epoch:04d}.png")
    plot_image_grid(generated, rows=num_classes, cols=n_per_class,
                    save_path=save_path,
                    title=f"Generated Images — Epoch {epoch}")


def train_gan(X_train, y_train, epochs=None, batch_size=None,
              save_interval=10, subset_fraction=0.1):
    """
    Full GAN training loop with curriculum learning.

    Args:
        X_train: training images, shape (N, 64, 64, 1), normalised [-1, 1]
        y_train: training labels, shape (N,)
        epochs: number of epochs (default from config)
        batch_size: batch size (default from config)
        save_interval: save sample images every N epochs
        subset_fraction: fraction of data to use (for speed)
    """
    epochs = epochs or GAN_EPOCHS
    batch_size = batch_size or GAN_BATCH_SIZE

    set_seed()

    # ── Subset data for speed on CPU ──
    if subset_fraction < 1.0:
        indices = np.random.choice(len(X_train), int(len(X_train) * subset_fraction), replace=False)
        X_train = X_train[indices]
        y_train = y_train[indices]
        print(f"[INFO] Subsampled data to {len(X_train)} samples ({subset_fraction*100}%) for speed.")

    # ── Ensure directories exist ──
    os.makedirs(CHECKPOINTS_DIR, exist_ok=True)
    os.makedirs(LOGS_DIR, exist_ok=True)
    samples_dir = os.path.join(OUTPUTS_DIR, "gan_samples")
    os.makedirs(samples_dir, exist_ok=True)

    # ── Build models ──
    generator = build_generator(latent_dim=LATENT_DIM, num_classes=NUM_CLASSES)
    discriminator = build_discriminator(num_classes=NUM_CLASSES)

    print("\n[INFO] Generator summary:")
    generator.summary(print_fn=lambda x: print(f"  {x}"))
    print("\n[INFO] Discriminator summary:")
    discriminator.summary(print_fn=lambda x: print(f"  {x}"))

    # ── Optimizers ──
    gen_optimizer = tf.keras.optimizers.Adam(
        learning_rate=GAN_LR, beta_1=GAN_BETA1, beta_2=GAN_BETA2
    )
    disc_optimizer = tf.keras.optimizers.Adam(
        learning_rate=GAN_LR, beta_1=GAN_BETA1, beta_2=GAN_BETA2
    )

    # ── Loss logging ──
    log_path = os.path.join(LOGS_DIR, "gan_training_log.csv")
    with open(log_path, "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["epoch", "stage", "d_loss", "g_loss",
                          "d_wasserstein", "gp", "num_classes"])

    g_losses_all, d_losses_all = [], []
    prev_stage = None

    # ── Training loop ──
    for epoch in range(epochs):
        stage = get_curriculum_stage(epoch)

        # Print stage transition
        print_stage_transition(epoch, epoch - 1 if epoch > 0 else None)

        # ── Filter data by curriculum stage ──
        X_stage, y_stage, active_classes = get_curriculum_batch(
            X_train, y_train, epoch
        )
        num_active = len(active_classes)

        # Shuffle
        perm = np.random.permutation(len(X_stage))
        X_stage = X_stage[perm]
        y_stage = y_stage[perm]

        n_batches = max(1, len(X_stage) // batch_size)
        epoch_d_loss, epoch_g_loss = [], []
        epoch_d_wass, epoch_gp = [], []

        pbar = tqdm(range(n_batches), desc=f"Epoch {epoch+1}/{epochs}",
                    leave=False, ncols=100)

        for batch_idx in pbar:
            start = batch_idx * batch_size
            end = start + batch_size
            real_batch = X_stage[start:end]
            label_batch = y_stage[start:end]
            actual_bs = len(real_batch)

            if actual_bs < 2:
                continue

            real_tf = tf.constant(real_batch, dtype=tf.float32)
            label_tf = tf.constant(label_batch.reshape(-1, 1), dtype=tf.int32)

            # ── Train discriminator (N_CRITIC times) ──
            for _ in range(N_CRITIC):
                d_loss_total, d_wass, gp = train_discriminator_step(
                    generator, discriminator,
                    real_tf, label_tf,
                    actual_bs, LATENT_DIM, disc_optimizer
                )

            epoch_d_loss.append(float(d_loss_total))
            epoch_d_wass.append(float(d_wass))
            epoch_gp.append(float(gp))

            # ── Train generator ──
            # Random labels for generator (from active classes only)
            gen_labels = np.random.randint(0, num_active, (actual_bs, 1)).astype(np.int32)
            gen_labels_tf = tf.constant(gen_labels)

            g_loss = train_generator_step(
                generator, discriminator,
                gen_labels_tf, actual_bs, LATENT_DIM, gen_optimizer
            )
            epoch_g_loss.append(float(g_loss))

            pbar.set_postfix({
                "D": f"{float(d_loss_total):.4f}",
                "G": f"{float(g_loss):.4f}"
            })

        # ── Epoch summary ──
        mean_d = np.mean(epoch_d_loss) if epoch_d_loss else 0
        mean_g = np.mean(epoch_g_loss) if epoch_g_loss else 0
        mean_wass = np.mean(epoch_d_wass) if epoch_d_wass else 0
        mean_gp_val = np.mean(epoch_gp) if epoch_gp else 0

        g_losses_all.append(mean_g)
        d_losses_all.append(mean_d)

        print(f"Epoch {epoch+1}/{epochs} | Stage {stage} | "
              f"D_loss: {mean_d:.4f} | G_loss: {mean_g:.4f} | "
              f"W_dist: {mean_wass:.4f} | GP: {mean_gp_val:.4f}")

        # ── Log to CSV ──
        with open(log_path, "a", newline="") as f:
            writer = csv.writer(f)
            writer.writerow([epoch + 1, stage, mean_d, mean_g,
                              mean_wass, mean_gp_val, num_active])

        # ── Save sample images ──
        if (epoch + 1) % save_interval == 0 or epoch == 0:
            generate_and_save_images(generator, epoch + 1,
                                     num_active, samples_dir)

        # ── Save stage checkpoints ──
        if prev_stage is not None and stage != prev_stage:
            ckpt_path = os.path.join(
                MODELS_DIR, f"generator_stage{prev_stage}.keras"
            )
            safe_save_model(generator, ckpt_path)
            print(f"[INFO] Stage {prev_stage} checkpoint saved → {ckpt_path}")

        prev_stage = stage

        # ── Periodic checkpoint ──
        if (epoch + 1) % 25 == 0:
            ckpt_path = os.path.join(
                CHECKPOINTS_DIR, f"generator_epoch_{epoch+1:04d}.keras"
            )
            safe_save_model(generator, ckpt_path)

        # ── Model collapse detection ──
        if len(g_losses_all) > 20:
            recent_g = g_losses_all[-20:]
            if max(recent_g) - min(recent_g) < 0.001:
                print("[WARN] Possible model collapse detected! "
                      "Generator loss is stagnant.")

    # ── Save final models ──
    final_gen_path = os.path.join(MODELS_DIR, "generator_stage3.keras")
    final_disc_path = os.path.join(MODELS_DIR, "discriminator_final.keras")
    safe_save_model(generator, final_gen_path)
    safe_save_model(discriminator, final_disc_path)

    # ── Plot loss curves ──
    plot_loss_curves(
        {"Generator Loss": g_losses_all, "Discriminator Loss": d_losses_all},
        save_path=os.path.join(OUTPUTS_DIR, "gan_loss_curves.png"),
        title="GAN Training Loss (Curriculum Learning)"
    )

    print(f"\n[INFO] Training complete! {epochs} epochs.")
    print(f"[INFO] Logs: {log_path}")
    print(f"[INFO] Samples: {samples_dir}")

    return generator, discriminator

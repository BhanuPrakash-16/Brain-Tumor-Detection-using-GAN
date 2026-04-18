"""
Main entry point for Brain Tumour Detection & Classification Pipeline.

Usage:
    python main.py preprocess          # Preprocess raw dataset
    python main.py train-gan           # Train conditional GAN
    python main.py generate            # Generate synthetic images
    python main.py train-classifier    # Train baseline + augmented classifiers
    python main.py evaluate            # Run evaluation metrics
    python main.py all                 # Run full pipeline

Optional flags:
    --epochs N          Override epoch count
    --batch-size N      Override batch size
    --num-synthetic N   Number of synthetic images per class
"""
import os
import sys
import argparse
import numpy as np

# Ensure project root is on path
PROJECT_ROOT = os.path.dirname(os.path.abspath(__file__))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)


def cmd_preprocess(args):
    """Preprocess raw dataset."""
    from src.utils.config import ensure_dirs
    from src.data.preprocessing import preprocess_and_save

    ensure_dirs()
    preprocess_and_save()


def cmd_train_gan(args):
    """Train the conditional GAN with curriculum learning."""
    from src.utils.config import ensure_dirs
    from src.data.preprocessing import load_processed_data
    from src.gan.train_gan import train_gan

    ensure_dirs()

    print("[INFO] Loading preprocessed GAN data…")
    X_train, y_train, X_val, y_val = load_processed_data("gan")
    print(f"[INFO] Loaded {len(X_train)} training, {len(X_val)} validation images")

    train_gan(X_train, y_train,
              epochs=args.epochs,
              batch_size=args.batch_size)


def cmd_generate(args):
    """Generate synthetic images using the trained GAN."""
    from src.utils.config import ensure_dirs
    from src.augmentation.generate_synthetic import generate_synthetic_images

    ensure_dirs()
    generate_synthetic_images(num_per_class=args.num_synthetic)


def cmd_train_classifier(args):
    """Train baseline and augmented classifiers."""
    from src.utils.config import ensure_dirs, DATA_SYNTHETIC_DIR, CLASS_NAMES
    from src.data.preprocessing import load_processed_data
    from src.classifier.train_classifier import train_baseline_and_augmented

    ensure_dirs()

    print("[INFO] Loading preprocessed classifier data…")
    X_train, y_train, X_val, y_val = load_processed_data("classifier")
    print(f"[INFO] Loaded {len(X_train)} training, {len(X_val)} validation images")

    # Check for synthetic data
    X_syn, y_syn = None, None
    syn_dir = DATA_SYNTHETIC_DIR
    if os.path.isdir(syn_dir) and any(
        os.path.isdir(os.path.join(syn_dir, c)) for c in CLASS_NAMES
    ):
        print("[INFO] Loading synthetic data for augmented training…")
        from src.data.preprocessing import load_raw_images, normalise_classifier
        from src.utils.config import CLASSIFIER_IMG_SIZE, CLASS_TO_IDX

        # Load synthetic images
        syn_images, syn_labels = [], []
        for class_name in CLASS_NAMES:
            class_dir = os.path.join(syn_dir, class_name)
            if not os.path.isdir(class_dir):
                continue
            from PIL import Image as PILImage
            files = [f for f in os.listdir(class_dir)
                     if f.lower().endswith((".png", ".jpg", ".jpeg"))]
            for fname in files:
                try:
                    img = PILImage.open(os.path.join(class_dir, fname)).convert("L")
                    img = img.resize((CLASSIFIER_IMG_SIZE, CLASSIFIER_IMG_SIZE),
                                     PILImage.LANCZOS)
                    arr = np.array(img, dtype=np.float32) / 255.0
                    arr = np.expand_dims(arr, axis=-1)
                    syn_images.append(arr)
                    syn_labels.append(CLASS_TO_IDX[class_name])
                except Exception:
                    pass

        if syn_images:
            X_syn = np.array(syn_images, dtype=np.float32)
            y_syn = np.array(syn_labels, dtype=np.int32)
            print(f"[INFO] Loaded {len(X_syn)} synthetic images")
        else:
            print("[WARN] No synthetic images found. Training baseline only.")
    else:
        print("[WARN] Synthetic data directory not found. Training baseline only.")

    train_baseline_and_augmented(
        X_train, y_train, X_val, y_val,
        X_synthetic=X_syn, y_synthetic=y_syn,
        epochs=args.epochs, batch_size=args.batch_size
    )


def cmd_evaluate(args):
    """Run evaluation metrics on trained models."""
    import tensorflow as tf
    from src.utils.config import ensure_dirs, MODELS_DIR, OUTPUTS_DIR
    from src.data.preprocessing import load_processed_data
    from src.evaluation.classifier_metrics import evaluate_classifier, compare_models

    ensure_dirs()

    X_train_g, y_train_g, X_val_g, y_val_g = load_processed_data("gan")
    X_train_c, y_train_c, X_val_c, y_val_c = load_processed_data("classifier")

    # ── Evaluate classifiers ──
    baseline_path = os.path.join(MODELS_DIR, "classifier_baseline.keras")
    augmented_path = os.path.join(MODELS_DIR, "classifier_augmented.keras")

    results = {}

    if os.path.exists(baseline_path):
        print("\n[INFO] Evaluating baseline classifier…")
        baseline_model = tf.keras.models.load_model(baseline_path)
        results["baseline"] = evaluate_classifier(
            baseline_model, X_val_c, y_val_c,
            model_name="classifier_baseline"
        )
    else:
        print("[WARN] Baseline classifier not found. Skipping.")

    if os.path.exists(augmented_path):
        print("\n[INFO] Evaluating augmented classifier…")
        augmented_model = tf.keras.models.load_model(augmented_path)
        results["augmented"] = evaluate_classifier(
            augmented_model, X_val_c, y_val_c,
            model_name="classifier_augmented"
        )
    else:
        print("[WARN] Augmented classifier not found. Skipping.")

    if "baseline" in results and "augmented" in results:
        compare_models(results["baseline"], results["augmented"])

    # ── FID & FS scores ──
    gen_path = os.path.join(MODELS_DIR, "generator_stage3.keras")
    if os.path.exists(gen_path):
        print("\n[INFO] Computing FID and FS scores…")
        from src.evaluation.fid import compute_fid_score, compute_per_class_fid
        from src.evaluation.fs import compute_fs_score
        from src.augmentation.generate_synthetic import generate_synthetic_images

        # Generate a sample set for evaluation
        gen_model = tf.keras.models.load_model(gen_path)
        X_syn, y_syn = generate_synthetic_images(
            generator=gen_model, num_per_class=100,
            save_files=False
        )

        # Overall FID (using GAN-size images)
        fid = compute_fid_score(
            X_train_g[:500], X_syn[:500] if len(X_syn) > 500 else X_syn
        )

        # Per-class FID
        per_class_fid = compute_per_class_fid(
            X_train_g, y_train_g,
            (X_syn * 2.0) - 1.0,  # convert [0,1] back to [-1,1] for FID
            y_syn
        )

        # Save results
        np.save(os.path.join(OUTPUTS_DIR, "per_class_fid.npy"), per_class_fid)

        # FS score (if augmented classifier exists)
        if "augmented" in results:
            fs = compute_fs_score(
                X_val_c[:200], X_syn[:200],
                augmented_model
            )
    else:
        print("[WARN] Generator not found. Skipping FID/FS evaluation.")

    print("\n[INFO] Evaluation complete!")


def cmd_all(args):
    """Run the full pipeline."""
    print("\n" + "=" * 60)
    print("  RUNNING FULL PIPELINE")
    print("=" * 60)

    print("\n\n" + "#" * 60)
    print("  STEP 1/5: PREPROCESSING")
    print("#" * 60)
    cmd_preprocess(args)

    print("\n\n" + "#" * 60)
    print("  STEP 2/5: GAN TRAINING")
    print("#" * 60)
    cmd_train_gan(args)

    print("\n\n" + "#" * 60)
    print("  STEP 3/5: SYNTHETIC IMAGE GENERATION")
    print("#" * 60)
    cmd_generate(args)

    print("\n\n" + "#" * 60)
    print("  STEP 4/5: CLASSIFIER TRAINING")
    print("#" * 60)
    cmd_train_classifier(args)

    print("\n\n" + "#" * 60)
    print("  STEP 5/5: EVALUATION")
    print("#" * 60)
    cmd_evaluate(args)

    print("\n\n" + "=" * 60)
    print("  PIPELINE COMPLETE!")
    print("  Launch the Streamlit app: streamlit run app/streamlit_app.py")
    print("=" * 60)


def main():
    parser = argparse.ArgumentParser(
        description="Brain Tumour Detection & Classification Pipeline",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  python main.py preprocess
  python main.py train-gan --epochs 100 --batch-size 32
  python main.py generate --num-synthetic 500
  python main.py train-classifier --epochs 30
  python main.py evaluate
  python main.py all --epochs 150
        """
    )

    subparsers = parser.add_subparsers(dest="command", help="Pipeline command")

    # Common arguments
    for name, func in [
        ("preprocess", cmd_preprocess),
        ("train-gan", cmd_train_gan),
        ("generate", cmd_generate),
        ("train-classifier", cmd_train_classifier),
        ("evaluate", cmd_evaluate),
        ("all", cmd_all),
    ]:
        sub = subparsers.add_parser(name)
        sub.add_argument("--epochs", type=int, default=None,
                         help="Override epoch count")
        sub.add_argument("--batch-size", type=int, default=None,
                         help="Override batch size")
        sub.add_argument("--num-synthetic", type=int, default=500,
                         help="Synthetic images per class (for 'generate')")
        sub.set_defaults(func=func)

    args = parser.parse_args()

    if args.command is None:
        parser.print_help()
        return

    args.func(args)


if __name__ == "__main__":
    main()

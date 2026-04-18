"""
Streamlit Deployment App — Brain Tumour Detection & Classification
4 Tabs: Prediction, Explainability, Synthetic Generation, Curriculum Journey
"""
import os
import sys
import numpy as np
import streamlit as st
import tensorflow as tf
from PIL import Image
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

# ── Add project root to path ──
PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

from src.utils.config import (
    CLASS_NAMES, IDX_TO_CLASS, NUM_CLASSES,
    LATENT_DIM, MODELS_DIR, OUTPUTS_DIR,
    CLASSIFIER_IMG_SIZE, GAN_IMG_SIZE
)

# ─── Page Config ───
st.set_page_config(
    page_title="Brain Tumour Detection AI",
    page_icon="🧠",
    layout="wide",
    initial_sidebar_state="expanded"
)

# ─── Custom CSS ───
st.markdown("""
<style>
    .main-header {
        font-size: 2.5rem;
        font-weight: 700;
        background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
        text-align: center;
        margin-bottom: 0.5rem;
    }
    .sub-header {
        text-align: center;
        color: #666;
        font-size: 1.1rem;
        margin-bottom: 2rem;
    }
    .metric-card {
        background: linear-gradient(135deg, #f5f7fa 0%, #c3cfe2 100%);
        border-radius: 12px;
        padding: 1.5rem;
        text-align: center;
        box-shadow: 0 4px 6px rgba(0,0,0,0.1);
    }
    .prediction-result {
        background: linear-gradient(135deg, #a8edea 0%, #fed6e3 100%);
        border-radius: 16px;
        padding: 2rem;
        text-align: center;
        margin: 1rem 0;
    }
    .stTabs [data-baseweb="tab-list"] {
        gap: 8px;
    }
    .stTabs [data-baseweb="tab"] {
        border-radius: 8px;
        padding: 8px 20px;
    }
</style>
""", unsafe_allow_html=True)

# ─── Header ───
st.markdown('<h1 class="main-header">🧠 Brain Tumour Detection AI</h1>', unsafe_allow_html=True)
st.markdown('<p class="sub-header">GAN-Augmented Classification with Curriculum Learning</p>', unsafe_allow_html=True)


# ─── Model Loading ───
@st.cache_resource
def load_classifier():
    """Load the best available classifier model."""
    paths = [
        os.path.join(MODELS_DIR, "classifier_augmented.keras"),
        os.path.join(MODELS_DIR, "classifier_augmented_best.keras"),
        os.path.join(MODELS_DIR, "classifier_baseline.keras"),
        os.path.join(MODELS_DIR, "classifier_baseline_best.keras"),
    ]
    for path in paths:
        if os.path.exists(path):
            model = tf.keras.models.load_model(path, safe_mode=False)
            return model, os.path.basename(path)
    return None, None


@st.cache_resource
def load_generator():
    """Load the best available generator model."""
    paths = [
        os.path.join(MODELS_DIR, "generator_stage3.keras"),
        os.path.join(MODELS_DIR, "generator_stage2.keras"),
        os.path.join(MODELS_DIR, "generator_stage1.keras"),
    ]
    for path in paths:
        if os.path.exists(path):
            model = tf.keras.models.load_model(path, safe_mode=False)
            return model, os.path.basename(path)
    return None, None


def preprocess_uploaded_image(uploaded_file, target_size):
    """Preprocess an uploaded image for inference."""
    img = Image.open(uploaded_file).convert("L")
    img = img.resize((target_size, target_size), Image.LANCZOS)
    arr = np.array(img, dtype=np.float32) / 255.0
    arr = np.expand_dims(arr, axis=-1)
    return arr


# ─── Sidebar ───
with st.sidebar:
    st.markdown("## 📊 System Status")

    classifier, clf_name = load_classifier()
    generator, gen_name = load_generator()

    if classifier:
        st.success(f"✅ Classifier: {clf_name}")
    else:
        st.error("❌ No classifier model found")

    if generator:
        st.success(f"✅ Generator: {gen_name}")
    else:
        st.warning("⚠️ No generator model found")

    st.markdown("---")
    st.markdown("### 📋 Class Labels")
    for idx, name in enumerate(CLASS_NAMES):
        emoji = ["🔴", "🟡", "🟢", "🔵"][idx]
        st.markdown(f"{emoji} **{idx}**: {name.title()}")

    st.markdown("---")
    st.markdown("### ℹ️ About")
    st.markdown(
        "This system uses a **Conditional GAN** with "
        "**WGAN-GP** loss and **Curriculum Learning** "
        "to generate synthetic MRI images and improve "
        "tumour classification accuracy."
    )


# ─── Tabs ───
tab1, tab2, tab3, tab4 = st.tabs([
    "🔍 Prediction",
    "🧪 Explainability",
    "🎨 Synthetic Generation",
    "📈 Curriculum Journey"
])


# ═══════════════════════════════════════════════════════════
# TAB 1: PREDICTION
# ═══════════════════════════════════════════════════════════
with tab1:
    st.markdown("### Upload an MRI Image for Classification")

    col1, col2 = st.columns([1, 1])

    with col1:
        uploaded_file = st.file_uploader(
            "Choose an MRI image…",
            type=["jpg", "jpeg", "png", "bmp"],
            key="prediction_uploader"
        )

        if uploaded_file is not None:
            image = preprocess_uploaded_image(uploaded_file, CLASSIFIER_IMG_SIZE)
            st.image(image.squeeze(), caption="Uploaded MRI", use_container_width=True, clamp=True)

    with col2:
        if uploaded_file is not None and classifier is not None:
            img_batch = np.expand_dims(image, 0)
            predictions = classifier.predict(img_batch, verbose=0)
            pred_class = np.argmax(predictions[0])
            confidence = predictions[0][pred_class] * 100
            pred_name = IDX_TO_CLASS[pred_class].title()

            st.markdown(f"""
            <div class="prediction-result">
                <h2>🎯 {pred_name}</h2>
                <h3>Confidence: {confidence:.1f}%</h3>
            </div>
            """, unsafe_allow_html=True)

            st.markdown("#### Class Probabilities")
            for idx, class_name in enumerate(CLASS_NAMES):
                prob = predictions[0][idx] * 100
                st.progress(prob / 100, text=f"{class_name.title()}: {prob:.1f}%")

        elif uploaded_file is not None and classifier is None:
            st.error("⚠️ Classifier model not loaded. Please train the model first.")


# ═══════════════════════════════════════════════════════════
# TAB 2: EXPLAINABILITY (Grad-CAM)
# ═══════════════════════════════════════════════════════════
with tab2:
    st.markdown("### Grad-CAM Explainability")
    st.markdown("Visualise which regions of the MRI most influence the model's prediction.")

    uploaded_gradcam = st.file_uploader(
        "Upload an MRI image for Grad-CAM…",
        type=["jpg", "jpeg", "png", "bmp"],
        key="gradcam_uploader"
    )

    if uploaded_gradcam is not None and classifier is not None:
        image = preprocess_uploaded_image(uploaded_gradcam, CLASSIFIER_IMG_SIZE)

        col1, col2, col3 = st.columns([1, 1, 1])

        with col1:
            st.markdown("#### Original Image")
            st.image(image.squeeze(), use_container_width=True, clamp=True)

        # Generate Grad-CAM
        try:
            from src.explainability.gradcam import (
                get_gradcam_heatmap, overlay_heatmap
            )

            img_batch = np.expand_dims(image, 0)
            predictions = classifier.predict(img_batch, verbose=0)
            pred_class = np.argmax(predictions[0])
            confidence = predictions[0][pred_class] * 100

            heatmap = get_gradcam_heatmap(classifier, image, pred_class)
            overlay = overlay_heatmap(image, heatmap, alpha=0.4)

            with col2:
                st.markdown("#### Grad-CAM Heatmap")
                st.image(heatmap, use_container_width=True, clamp=True)

            with col3:
                st.markdown("#### Overlay")
                st.image(overlay, use_container_width=True, clamp=True)

            pred_name = IDX_TO_CLASS[pred_class].title()
            st.success(f"**Prediction:** {pred_name} ({confidence:.1f}% confidence)")
            st.info("🔍 Brighter regions in the heatmap indicate areas that "
                    "most influenced the model's prediction.")

        except Exception as e:
            st.error(f"Grad-CAM generation failed: {e}")

    elif uploaded_gradcam is not None:
        st.error("⚠️ Classifier model not loaded.")


# ═══════════════════════════════════════════════════════════
# TAB 3: SYNTHETIC GENERATION
# ═══════════════════════════════════════════════════════════
with tab3:
    st.markdown("### Generate Synthetic MRI Images")

    if generator is not None:
        col1, col2 = st.columns([1, 2])

        with col1:
            selected_class = st.selectbox(
                "Select Tumour Class",
                options=CLASS_NAMES,
                format_func=lambda x: x.title()
            )
            num_images = st.slider("Number of Images", 1, 16, 8)

            generate_btn = st.button("🎨 Generate Images", type="primary",
                                      use_container_width=True)

        with col2:
            if generate_btn:
                class_idx = CLASS_NAMES.index(selected_class)

                with st.spinner("Generating synthetic MRI images…"):
                    noise = tf.random.normal([num_images, LATENT_DIM])
                    labels = tf.constant(
                        np.full((num_images, 1), class_idx, dtype=np.int32)
                    )
                    generated = generator([noise, labels], training=False).numpy()
                    generated = (generated + 1.0) / 2.0  # [-1,1] → [0,1]
                    generated = np.clip(generated, 0, 1)

                st.markdown(f"#### Generated {selected_class.title()} MRI Images")

                cols_per_row = min(4, num_images)
                rows = (num_images + cols_per_row - 1) // cols_per_row

                for r in range(rows):
                    cols = st.columns(cols_per_row)
                    for c in range(cols_per_row):
                        idx = r * cols_per_row + c
                        if idx < num_images:
                            with cols[c]:
                                st.image(generated[idx].squeeze(),
                                         caption=f"Sample {idx + 1}",
                                         use_container_width=True, clamp=True)
    else:
        st.warning("⚠️ Generator model not loaded. Please train the GAN first.")


# ═══════════════════════════════════════════════════════════
# TAB 4: CURRICULUM JOURNEY
# ═══════════════════════════════════════════════════════════
with tab4:
    st.markdown("### Curriculum Learning Journey")
    st.markdown(
        "Track how the GAN's generation quality improves across curriculum stages: "
        "**Easy → Medium → Hard**"
    )

    # ── Stage descriptions ──
    stages = {
        1: {"name": "Stage 1 (Easy)", "classes": "No Tumor, Glioma",
            "epochs": "0–49", "emoji": "🟢"},
        2: {"name": "Stage 2 (Medium)", "classes": "No Tumor, Glioma, Pituitary",
            "epochs": "50–99", "emoji": "🟡"},
        3: {"name": "Stage 3 (Hard)", "classes": "All Classes",
            "epochs": "100+", "emoji": "🔴"},
    }

    for stage_num, info in stages.items():
        st.markdown(f"#### {info['emoji']} {info['name']}")
        st.markdown(f"**Classes:** {info['classes']} | **Epochs:** {info['epochs']}")

        # Try to load stage-specific generator
        stage_path = os.path.join(MODELS_DIR, f"generator_stage{stage_num}.keras")
        if os.path.exists(stage_path):
            try:
                stage_gen = tf.keras.models.load_model(stage_path, safe_mode=False)
                n_samples = 8
                noise = tf.random.normal([n_samples, LATENT_DIM])
                labels = tf.constant(
                    np.zeros((n_samples, 1), dtype=np.int32)
                )
                generated = stage_gen([noise, labels], training=False).numpy()
                generated = (generated + 1.0) / 2.0
                generated = np.clip(generated, 0, 1)

                cols = st.columns(n_samples)
                for i, col in enumerate(cols):
                    with col:
                        st.image(generated[i].squeeze(),
                                 use_container_width=True, clamp=True)

            except Exception as e:
                st.info(f"Could not load stage {stage_num} generator: {e}")
        else:
            st.info(f"Stage {stage_num} checkpoint not yet available. "
                    "Train the GAN to generate these.")

        st.markdown("---")

    # ── FID comparison chart ──
    st.markdown("#### 📊 Per-Class FID Improvement Across Stages")

    # Try to load FID results if they exist
    fid_results_path = os.path.join(OUTPUTS_DIR, "per_class_fid.npy")
    if os.path.exists(fid_results_path):
        try:
            fid_data = np.load(fid_results_path, allow_pickle=True).item()

            fig, ax = plt.subplots(figsize=(10, 5))
            classes = list(fid_data.keys())
            stages_list = list(fid_data[classes[0]].keys())

            x = np.arange(len(classes))
            width = 0.25

            for i, stage in enumerate(stages_list):
                values = [fid_data[c].get(stage, 0) for c in classes]
                ax.bar(x + i * width, values, width, label=f"Stage {stage}")

            ax.set_xlabel("Tumour Class")
            ax.set_ylabel("FID Score (lower = better)")
            ax.set_title("Per-Class FID Across Curriculum Stages")
            ax.set_xticks(x + width)
            ax.set_xticklabels([c.title() for c in classes])
            ax.legend()
            ax.grid(axis="y", alpha=0.3)
            plt.tight_layout()

            st.pyplot(fig)
            plt.close()

        except Exception as e:
            st.info(f"Could not load FID data: {e}")
    else:
        st.info("📊 FID comparison data will be available after running evaluation. "
                "Run `python main.py evaluate` to generate these metrics.")

    # ── Show GAN loss curves if available ──
    loss_curve_path = os.path.join(OUTPUTS_DIR, "gan_loss_curves.png")
    if os.path.exists(loss_curve_path):
        st.markdown("#### 📉 GAN Training Loss Curves")
        st.image(loss_curve_path, use_container_width=True)

    # ── Show accuracy comparison if available ──
    acc_comp_path = os.path.join(OUTPUTS_DIR, "accuracy_comparison.png")
    if os.path.exists(acc_comp_path):
        st.markdown("#### 🎯 Classifier Accuracy Comparison")
        st.image(acc_comp_path, use_container_width=True)


# ─── Footer ───
st.markdown("---")
st.markdown(
    "<div style='text-align: center; color: #888; padding: 1rem;'>"
    "🧠 Brain Tumour Detection AI — Powered by Conditional GANs with Curriculum Learning"
    "</div>",
    unsafe_allow_html=True
)

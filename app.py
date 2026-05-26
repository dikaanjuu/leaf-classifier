"""
🌿 Leaf Condition Classifier — Streamlit App
Klasifikasi kondisi daun: Sehat atau Kering
Deploy ke: Streamlit Cloud
"""

import streamlit as st
import numpy as np
from PIL import Image

# ── Page Config ────────────────────────────────────────────
st.set_page_config(
    page_title="🌿 Leaf Classifier",
    page_icon="🌿",
    layout="centered",
    initial_sidebar_state="collapsed",
)

# ── CSS Kustom ──────────────────────────────────────────────
st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Plus+Jakarta+Sans:wght@400;600;700&display=swap');

html, body, [class*="css"] {
    font-family: 'Plus Jakarta Sans', sans-serif;
}

/* Background */
.stApp {
    background: linear-gradient(135deg, #0f1f0f 0%, #1a3a1a 50%, #0d2d14 100%);
    min-height: 100vh;
}

/* Header */
.hero-title {
    text-align: center;
    font-size: 2.6rem;
    font-weight: 700;
    color: #a8e6a3;
    letter-spacing: -0.5px;
    margin-bottom: 0.2rem;
}

.hero-sub {
    text-align: center;
    color: #6fbf73;
    font-size: 1rem;
    margin-bottom: 2.5rem;
}

/* Card */
.result-card {
    background: rgba(255,255,255,0.06);
    border: 1px solid rgba(168,230,163,0.2);
    border-radius: 18px;
    padding: 2rem;
    text-align: center;
    backdrop-filter: blur(10px);
    margin-top: 1.5rem;
}

.label-sehat {
    font-size: 2rem;
    font-weight: 700;
    color: #69f0ae;
}

.label-kering {
    font-size: 2rem;
    font-weight: 700;
    color: #ff7043;
}

.confidence-text {
    font-size: 1.1rem;
    color: #b0bec5;
    margin-top: 0.5rem;
}

/* Divider */
.divider {
    border: none;
    height: 1px;
    background: rgba(168,230,163,0.15);
    margin: 1.5rem 0;
}

/* Info box */
.info-box {
    background: rgba(105,240,174,0.08);
    border-left: 3px solid #69f0ae;
    border-radius: 0 10px 10px 0;
    padding: 0.8rem 1rem;
    color: #cfd8dc;
    font-size: 0.88rem;
    margin-bottom: 1rem;
}

/* Progress bar override */
.stProgress > div > div {
    background: linear-gradient(90deg, #69f0ae, #a8e6a3);
    border-radius: 999px;
}

/* Button */
.stButton > button {
    background: linear-gradient(135deg, #388e3c, #1b5e20);
    color: white;
    border: none;
    border-radius: 10px;
    padding: 0.6rem 2rem;
    font-family: 'Plus Jakarta Sans', sans-serif;
    font-weight: 600;
    transition: all 0.2s;
}

.stButton > button:hover {
    transform: translateY(-1px);
    box-shadow: 0 4px 16px rgba(105,240,174,0.25);
}
</style>
""", unsafe_allow_html=True)

# ── Model Loader ────────────────────────────────────────────
@st.cache_resource
def load_model():
    """Load model MobileNetV2."""
    try:
        import tensorflow as tf
        model = tf.keras.models.load_model("mobilenet_model.keras")
        return model, None
    except Exception as e:
        return None, str(e)


# ── Preprocessing ───────────────────────────────────────────
def preprocess_image(image: Image.Image) -> np.ndarray:
    """Resize dan preprocessing gambar."""
    
    img = image.convert("RGB")
    img = img.resize((224, 224))

    # Normalisasi image
    arr = np.array(img, dtype=np.float32) / 255.0

    # Tambah dimensi batch
    arr = np.expand_dims(arr, axis=0)

    return arr


# ── Prediction ──────────────────────────────────────────────
def predict(model, img_array: np.ndarray):
    """Prediksi kondisi daun."""
    
    CLASS_NAMES = ["Daun Kering", "Daun Sehat"]

    preds = model.predict(img_array, verbose=0)[0]

    idx = int(np.argmax(preds))
    label = CLASS_NAMES[idx]
    confidence = float(preds[idx]) * 100

    all_scores = {
        CLASS_NAMES[i]: float(preds[i]) * 100
        for i in range(len(CLASS_NAMES))
    }

    return label, confidence, all_scores


# ── UI Header ───────────────────────────────────────────────
st.markdown(
    '<h1 class="hero-title">🌿 Leaf Condition Classifier</h1>',
    unsafe_allow_html=True
)

st.markdown(
    '<p class="hero-sub">Identifikasi kondisi daun tanaman menggunakan Deep Learning (MobileNetV2)</p>',
    unsafe_allow_html=True
)

# ── Info Box ────────────────────────────────────────────────
st.markdown("""
<div class="info-box">
📌 Model dapat mengklasifikasikan daun ke dalam 2 kondisi:
<strong>Daun Sehat</strong> 🟢 atau
<strong>Daun Kering</strong> 🔴.
<br><br>
Upload gambar atau gunakan kamera untuk memulai analisis.
</div>
""", unsafe_allow_html=True)

# ── Load Model ──────────────────────────────────────────────
model, model_error = load_model()

if model_error:
    st.error(f"❌ Gagal memuat model: {model_error}")

    st.info(
        "Pastikan file `mobilenet_model.keras` tersedia "
        "di direktori yang sama dengan `app.py`."
    )

    st.stop()

else:
    st.success("✅ Model berhasil dimuat")

st.markdown('<hr class="divider">', unsafe_allow_html=True)

# ── Input Mode ──────────────────────────────────────────────
input_mode = st.radio(
    "Pilih metode input gambar:",
    ["📤 Upload Gambar", "📷 Kamera"],
    horizontal=True
)

image_input = None

# Upload
if input_mode == "📤 Upload Gambar":

    uploaded = st.file_uploader(
        "Upload gambar daun",
        type=["jpg", "jpeg", "png"],
        label_visibility="collapsed"
    )

    if uploaded:
        image_input = Image.open(uploaded)

# Kamera
else:

    cam_image = st.camera_input("Ambil foto daun")

    if cam_image:
        image_input = Image.open(cam_image)

# ── Prediction Section ──────────────────────────────────────
if image_input is not None:

    col1, col2 = st.columns([1, 1.2], gap="large")

    # Image Preview
    with col1:
        st.image(
            image_input,
            caption="Gambar Input",
            use_container_width=True
        )

    # Prediction
    with col2:

        with st.spinner("🔍 Menganalisis gambar..."):

            img_array = preprocess_image(image_input)

            label, confidence, all_scores = predict(
                model,
                img_array
            )

        # Result Style
        is_sehat = label == "Daun Sehat"

        label_class = (
            "label-sehat"
            if is_sehat
            else "label-kering"
        )

        emoji = "🟢" if is_sehat else "🔴"

        # Result Card
        st.markdown(f"""
        <div class="result-card">
            <div style="font-size:3rem">{emoji}</div>
            <div class="{label_class}">{label}</div>
            <div class="confidence-text">
                Confidence:
                <strong>{confidence:.1f}%</strong>
            </div>
        </div>
        """, unsafe_allow_html=True)

        # Probability Distribution
        st.markdown("")
        st.markdown("### Distribusi Probabilitas")

        for cls, score in sorted(
            all_scores.items(),
            key=lambda x: -x[1]
        ):

            st.write(f"`{cls}` — {score:.1f}%")

            st.progress(int(score))

    # ── Interpretation ─────────────────────────────────────
    st.markdown('<hr class="divider">', unsafe_allow_html=True)

    if is_sehat:

        st.success(
            "✅ **Daun Sehat** — "
            "Daun tampak dalam kondisi baik. "
            "Lanjutkan perawatan rutin dan pastikan "
            "kebutuhan air serta nutrisi terpenuhi."
        )

    else:

        st.warning(
            "⚠️ **Daun Kering** — "
            "Daun menunjukkan tanda-tanda kekeringan. "
            "Segera periksa sistem irigasi, kelembapan tanah, "
            "dan paparan sinar matahari."
        )

# ── Footer ──────────────────────────────────────────────────
st.markdown('<hr class="divider">', unsafe_allow_html=True)

st.markdown("""
<div style="text-align:center; color:#546e6a; font-size:0.8rem;">
🌿 Leaf Condition Classifier
&nbsp;|&nbsp;
Deep Learning Project
&nbsp;|&nbsp;
MobileNetV2 Transfer Learning
</div>
""", unsafe_allow_html=True)
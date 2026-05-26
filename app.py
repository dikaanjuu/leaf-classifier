"""
🌿 Leaf Condition Classifier — Streamlit App
Klasifikasi kondisi daun: Sehat atau Kering
Deploy ke: Streamlit Cloud
"""

import streamlit as st
import numpy as np
from PIL import Image
import tensorflow as tf

# ─────────────────────────────────────────────────────────────
# PAGE CONFIG
# ─────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="🌿 Leaf Classifier",
    page_icon="🌿",
    layout="centered",
    initial_sidebar_state="collapsed",
)

# ─────────────────────────────────────────────────────────────
# CUSTOM CSS
# ─────────────────────────────────────────────────────────────
st.markdown("""
<style>

@import url('https://fonts.googleapis.com/css2?family=Plus+Jakarta+Sans:wght@400;600;700&display=swap');

html, body, [class*="css"] {
    font-family: 'Plus Jakarta Sans', sans-serif;
}

/* Background */
.stApp {
    background: linear-gradient(
        135deg,
        #0f1f0f 0%,
        #1a3a1a 50%,
        #0d2d14 100%
    );
    min-height: 100vh;
}

/* Header */
.hero-title {
    text-align: center;
    font-size: 2.8rem;
    font-weight: 700;
    color: #a8e6a3;
    margin-bottom: 0.3rem;
}

.hero-sub {
    text-align: center;
    color: #7bc67e;
    font-size: 1rem;
    margin-bottom: 2rem;
}

/* Card */
.result-card {
    background: rgba(255,255,255,0.06);
    border: 1px solid rgba(168,230,163,0.2);
    border-radius: 20px;
    padding: 2rem;
    text-align: center;
    backdrop-filter: blur(10px);
    margin-top: 1rem;
}

.label-sehat {
    color: #69f0ae;
    font-size: 2rem;
    font-weight: 700;
}

.label-kering {
    color: #ff7043;
    font-size: 2rem;
    font-weight: 700;
}

.confidence-text {
    color: #cfd8dc;
    font-size: 1rem;
    margin-top: 0.5rem;
}

/* Divider */
.divider {
    border: none;
    height: 1px;
    background: rgba(255,255,255,0.1);
    margin: 1.5rem 0;
}

/* Info Box */
.info-box {
    background: rgba(105,240,174,0.08);
    border-left: 4px solid #69f0ae;
    border-radius: 0 10px 10px 0;
    padding: 1rem;
    color: #dfe6e9;
    margin-bottom: 1rem;
}

/* Progress Bar */
.stProgress > div > div {
    background: linear-gradient(
        90deg,
        #69f0ae,
        #a8e6a3
    );
}

/* Button */
.stButton > button {
    background: linear-gradient(
        135deg,
        #2e7d32,
        #1b5e20
    );
    color: white;
    border: none;
    border-radius: 10px;
    padding: 0.6rem 2rem;
    font-weight: 600;
}

.stButton > button:hover {
    transform: translateY(-1px);
    box-shadow: 0 4px 14px rgba(105,240,174,0.25);
}

</style>
""", unsafe_allow_html=True)

# ─────────────────────────────────────────────────────────────
# LOAD MODEL
# ─────────────────────────────────────────────────────────────
@st.cache_resource
def load_model():
    try:
        model = tf.keras.models.load_model(
            "mobilenet_clean.h5",
            compile=False
        )
        return model, None

    except Exception as e:
        return None, str(e)


# ─────────────────────────────────────────────────────────────
# PREPROCESS IMAGE
# ─────────────────────────────────────────────────────────────
def preprocess_image(image):

    img = image.convert("RGB")
    img = img.resize((224, 224))

    arr = np.array(img, dtype=np.float32)

    # TIDAK perlu /255 lagi
    # karena preprocessing sudah ada di model

    arr = np.expand_dims(arr, axis=0)

    return arr


# ─────────────────────────────────────────────────────────────
# PREDICT FUNCTION
# ─────────────────────────────────────────────────────────────
def predict(model, img_array):

    class_names = [
        "Daun Kering",
        "Daun Sehat"
    ]

    prediction = model.predict(
        img_array,
        verbose=0
    )[0]

    index = int(np.argmax(prediction))

    label = class_names[index]

    confidence = float(prediction[index]) * 100

    all_scores = {
        class_names[i]: float(prediction[i]) * 100
        for i in range(len(class_names))
    }

    return label, confidence, all_scores


# ─────────────────────────────────────────────────────────────
# HEADER
# ─────────────────────────────────────────────────────────────
st.markdown(
    """
    <h1 class="hero-title">
        🌿 Leaf Condition Classifier
    </h1>
    """,
    unsafe_allow_html=True
)

st.markdown(
    """
    <p class="hero-sub">
        Identifikasi kondisi daun tanaman menggunakan
        Deep Learning (MobileNetV2)
    </p>
    """,
    unsafe_allow_html=True
)

# ─────────────────────────────────────────────────────────────
# INFO BOX
# ─────────────────────────────────────────────────────────────
st.markdown("""
<div class="info-box">

📌 Model dapat mengklasifikasikan daun ke dalam
2 kondisi:

<b>Daun Sehat</b> 🟢
dan
<b>Daun Kering</b> 🔴

<br><br>

Upload gambar atau gunakan kamera
untuk memulai analisis.

</div>
""", unsafe_allow_html=True)

# ─────────────────────────────────────────────────────────────
# LOAD MODEL
# ─────────────────────────────────────────────────────────────
model, model_error = load_model()

if model_error:

    st.error(
        f"❌ Gagal memuat model:\n\n{model_error}"
    )

    st.info(
        "Pastikan file "
        "`mobilenet_clean.h5` "
        "berada pada folder yang sama dengan app.py"
    )

    st.stop()

else:

    st.success("✅ Model berhasil dimuat")

# ─────────────────────────────────────────────────────────────
# DIVIDER
# ─────────────────────────────────────────────────────────────
st.markdown(
    '<hr class="divider">',
    unsafe_allow_html=True
)

# ─────────────────────────────────────────────────────────────
# INPUT MODE
# ─────────────────────────────────────────────────────────────
input_mode = st.radio(
    "Pilih metode input gambar:",
    [
        "📤 Upload Gambar",
        "📷 Kamera"
    ],
    horizontal=True
)

image_input = None

# Upload Image
if input_mode == "📤 Upload Gambar":

    uploaded_file = st.file_uploader(
        "Upload gambar daun",
        type=["jpg", "jpeg", "png"],
        label_visibility="collapsed"
    )

    if uploaded_file is not None:
        image_input = Image.open(uploaded_file)

# Camera Input
else:

    camera_image = st.camera_input(
        "Ambil foto daun"
    )

    if camera_image is not None:
        image_input = Image.open(camera_image)

# ─────────────────────────────────────────────────────────────
# PREDICTION SECTION
# ─────────────────────────────────────────────────────────────
if image_input is not None:

    col1, col2 = st.columns(
        [1, 1.2],
        gap="large"
    )

    # IMAGE PREVIEW
    with col1:

        st.image(
            image_input,
            caption="Gambar Input",
            use_container_width=True
        )

    # PREDICTION RESULT
    with col2:

        with st.spinner(
            "🔍 Menganalisis gambar..."
        ):

            img_array = preprocess_image(
                image_input
            )

            label, confidence, all_scores = predict(
                model,
                img_array
            )

        # STYLE
        is_sehat = label == "Daun Sehat"

        label_class = (
            "label-sehat"
            if is_sehat
            else "label-kering"
        )

        emoji = (
            "🟢"
            if is_sehat
            else "🔴"
        )

        # RESULT CARD
        st.markdown(f"""
        <div class="result-card">

            <div style="font-size:3rem;">
                {emoji}
            </div>

            <div class="{label_class}">
                {label}
            </div>

            <div class="confidence-text">
                Confidence:
                <strong>{confidence:.2f}%</strong>
            </div>

        </div>
        """, unsafe_allow_html=True)

        st.markdown("")

        st.markdown(
            "### Distribusi Probabilitas"
        )

        # PROBABILITY BAR
        for cls, score in sorted(
            all_scores.items(),
            key=lambda x: -x[1]
        ):

            st.write(
                f"`{cls}` — {score:.2f}%"
            )

            st.progress(int(score))

    # ─────────────────────────────────────────────────────────
    # INTERPRETATION
    # ─────────────────────────────────────────────────────────
    st.markdown(
        '<hr class="divider">',
        unsafe_allow_html=True
    )

    if is_sehat:

        st.success(
            "✅ Daun terdeteksi dalam kondisi sehat. "
            "Tanaman tampak memiliki kondisi yang baik."
        )

    else:

        st.warning(
            "⚠️ Daun terdeteksi dalam kondisi kering. "
            "Periksa kelembapan tanah, irigasi, "
            "dan kebutuhan nutrisi tanaman."
        )

# ─────────────────────────────────────────────────────────────
# FOOTER
# ─────────────────────────────────────────────────────────────
st.markdown(
    '<hr class="divider">',
    unsafe_allow_html=True
)

st.markdown("""
<div style="
    text-align:center;
    color:#78909c;
    font-size:0.85rem;
">

🌿 Leaf Condition Classifier
&nbsp;|&nbsp;
Deep Learning Project
&nbsp;|&nbsp;
MobileNetV2 Transfer Learning

</div>
""", unsafe_allow_html=True)
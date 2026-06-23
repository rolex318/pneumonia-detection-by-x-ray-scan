import streamlit as st
import tensorflow as tf
import numpy as np
from PIL import Image
import cv2
import time

# --------------------------
# PAGE
# --------------------------

st.set_page_config(
    page_title="Chest X-Ray AI",
    page_icon="🩻",
    layout="centered"
)

# --------------------------
# CSS (FIXED: FORCE ALL TEXT WHITE)
# --------------------------

st.markdown("""
<style>

/* GLOBAL BACKGROUND */
.stApp{
    background: linear-gradient(135deg, #001F54, #0059B3, #CC0000);
    color: white !important;
}

/* FORCE ALL TEXT WHITE */
html, body, [class*="css"]  {
    color: white !important;
}

/* HEADINGS */
h1, h2, h3, h4, h5, h6 {
    color: white !important;
}

/* PARAGRAPH + MARKDOWN */
p, span, label, div {
    color: white !important;
}

/* STREAMLIT TEXT BLOCKS */
.stMarkdown, .stText, .st-bb, .st-at, .st-cq, .st-dv {
    color: white !important;
}

/* CARD */
.card{
    background: rgba(255,255,255,0.12);
    padding:30px;
    border-radius:25px;
    backdrop-filter:blur(15px);
    box-shadow:0 8px 40px rgba(0,0,0,.35);
}

/* TITLE ANIMATION */
@keyframes pulse{
    0%{transform:scale(1);}
    50%{transform:scale(1.04);}
    100%{transform:scale(1);}
}

.title{
    font-size:50px;
    font-weight:900;
    text-align:center;
    animation:pulse 2s infinite;
    color: white !important;
}

.subtitle{
    text-align:center;
    font-size:18px;
    color:white !important;
}

/* BUTTON */
.stButton>button{
    width:100%;
    height:65px;
    border:none;
    border-radius:16px;
    font-size:24px;
    font-weight:bold;
    background: linear-gradient(90deg, #00FF00, #FFD700);
    color:white !important;
}

.stButton>button:hover{
    transform: scale(1.04);
    transition:.3s;
}

/* FILE UPLOADER */
[data-testid="stFileUploader"] section{
    background: linear-gradient(90deg, #0B3D91, #E63946);
    padding:20px;
    border-radius:20px;
    border:2px solid white;
    color:white !important;
}

/* UPLOAD BUTTON */
[data-testid="stFileUploader"] button{
    background: linear-gradient(90deg, #00B4FF, #0057FF);
    color:white !important;
    border:none;
    border-radius:12px;
    font-size:18px;
    font-weight:bold;
}

</style>
""", unsafe_allow_html=True)

# --------------------------
# MODEL
# --------------------------

model = tf.keras.models.load_model("Model/pneumonia_model.h5")

dummy = np.zeros((1, 224, 224, 3), dtype=np.float32)
model.predict(dummy, verbose=0)

base = model.layers[0]

# --------------------------
# PREPROCESS
# --------------------------

def preprocess(img):
    display = np.array(img.convert("RGB").resize((224, 224)))
    x = display.astype("float32") / 255.0
    x = np.expand_dims(x, axis=0)
    return x, display

# --------------------------
# GRAD CAM
# --------------------------

def gradcam(img_array, display_img):

    try:
        last_conv = base.get_layer("Conv_1")
    except:
        last_conv = base.layers[-5]

    grad_model = tf.keras.Model(
        inputs=base.input,
        outputs=[last_conv.output, base.output]
    )

    with tf.GradientTape() as tape:
        conv_out, preds = grad_model(img_array)
        loss = preds[:, 0]

    grads = tape.gradient(loss, conv_out)
    weights = tf.reduce_mean(grads, axis=(0, 1, 2))
    cam = tf.reduce_sum(weights * conv_out[0], axis=-1)

    cam = cam.numpy()
    cam = np.maximum(cam, 0)
    cam = cam / (cam.max() + 1e-8)

    cam = cv2.resize(cam, (224, 224))
    heat = np.uint8(255 * cam)
    heat = cv2.applyColorMap(heat, cv2.COLORMAP_JET)

    overlay = cv2.addWeighted(display_img, 0.6, heat, 0.4, 0)
    return overlay

# --------------------------
# HEADER
# --------------------------

st.markdown("""
<div class='card'>
<div class='title'>🩻 Chest X-Ray AI</div>
<br>
<div class='subtitle'>Deep Learning Pneumonia Detection</div>
</div>
""", unsafe_allow_html=True)

st.write("")

# --------------------------
# HERO IMAGE
# --------------------------

st.image(
    "https://images.unsplash.com/photo-1581595219315-a187dd40c322",
    width=450
)

st.write("")

# --------------------------
# UPLOAD
# --------------------------

st.markdown("## 📤 Upload X-Ray")

uploaded = st.file_uploader(
    "Upload your X-ray image",
    type=["jpg", "jpeg", "png"]
)

# --------------------------
# PREDICT
# --------------------------

if uploaded:

    original = Image.open(uploaded)

    x, display = preprocess(original)

    st.image(display, caption="Uploaded X-Ray", width=450)

    if st.button("🔍 Predict + Explain"):

        status = st.empty()
        bar = st.progress(0)

        for i in range(101):
            status.markdown(
                f"<h3 style='text-align:center;color:white'>🩻 AI Scanning... {i}%</h3>",
                unsafe_allow_html=True
            )
            bar.progress(i)
            time.sleep(0.01)

        pred = model.predict(x, verbose=0)
        score = float(pred[0][0])

        status.empty()
        bar.empty()

        st.markdown("---")

        if score >= 0.5:
            st.error(f"🫁 PNEUMONIA\nConfidence: {score*100:.2f}%")
        else:
            st.success(f"✅ NORMAL\nConfidence: {(1-score)*100:.2f}%")

        st.progress(int(score * 100))

        st.markdown("## 🔥 Explain Prediction")

        heat = gradcam(x, display)

        c1, c2 = st.columns(2)

        with c1:
            st.image(display, caption="Original", width=300)

        with c2:
            st.image(heat, caption="Grad-CAM Heatmap", width=300)

# --------------------------
# FOOTER
# --------------------------

st.markdown("""
<br><br>
<center>Built with ❤️ CHINMAYA</center>
""", unsafe_allow_html=True)
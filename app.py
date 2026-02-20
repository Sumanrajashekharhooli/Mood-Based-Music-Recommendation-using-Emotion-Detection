import streamlit as st
import numpy as np
import cv2
import time
import webbrowser
from tensorflow.keras.models import load_model
from PIL import Image

# -------------------------
# Streamlit Page Config
# -------------------------
st.set_page_config(
    page_title="Mood Based Music Recommender",
    page_icon="🎧",
    layout="centered"
)

# -------------------------
# Custom CSS for Design & Animations
# -------------------------
st.markdown(
    """
    <style>
    body {
        background: radial-gradient(circle at top, #1e293b, #020617);
        color: #e5e7eb;
        font-family: "Segoe UI", system-ui, -apple-system, BlinkMacSystemFont;
    }
    .main {
        background: transparent;
    }
    .glass-card {
        background: rgba(15, 23, 42, 0.8);
        border-radius: 24px;
        padding: 24px 24px 30px 24px;
        border: 1px solid rgba(148, 163, 184, 0.3);
        box-shadow: 0 18px 45px rgba(15, 23, 42, 0.9);
    }
    .title-text {
        font-size: 32px;
        font-weight: 700;
        background: linear-gradient(90deg, #38bdf8, #a855f7, #f97316);
        -webkit-background-clip: text;
        color: transparent;
        text-align: center;
        margin-bottom: 4px;
    }
    .subtitle-text {
        font-size: 15px;
        color: #cbd5f5;
        text-align: center;
        margin-bottom: 20px;
    }
    .pulse-dot {
        width: 12px;
        height: 12px;
        border-radius: 999px;
        background: #22c55e;
        box-shadow: 0 0 0 rgba(34, 197, 94, 0.7);
        animation: pulse 1.4s infinite;
        display: inline-block;
        margin-right: 6px;
    }
    @keyframes pulse {
        0% { transform: scale(0.9); box-shadow: 0 0 0 0 rgba(34, 197, 94, 0.7); }
        70% { transform: scale(1.1); box-shadow: 0 0 0 18px rgba(34, 197, 94, 0); }
        100% { transform: scale(0.9); box-shadow: 0 0 0 0 rgba(34, 197, 94, 0); }
    }
    .emotion-badge {
        display: inline-block;
        padding: 6px 16px;
        border-radius: 999px;
        font-weight: 600;
        font-size: 18px;
        color: white;
        margin-top: 10px;
    }
    .emotion-happy {
        background: linear-gradient(90deg, #22c55e, #a3e635);
    }
    .emotion-sad {
        background: linear-gradient(90deg, #3b82f6, #6366f1);
    }
    .countdown-text {
        font-size: 18px;
        color: #e5e7eb;
        margin-top: 10px;
    }
    .song-link {
        font-size: 16px;
        margin-top: 10px;
    }
    </style>
    """,
    unsafe_allow_html=True
)

# -------------------------
# Load Model (cached)
# -------------------------
@st.cache_resource
def load_emotion_model():
    model = load_model("happy_sad_model.h5")
    return model

model = load_emotion_model()

# -------------------------
# Face Detector
# -------------------------
face_cascade = cv2.CascadeClassifier(cv2.data.haarcascades +
                                     "haarcascade_frontalface_default.xml")

IMG_SIZE = 128

# -------------------------
# Song Mapping
# -------------------------
emotion_to_song = {
    "happy": "https://www.youtube.com/watch?v=ZbZSe6N_BXs",
    "sad": "https://www.youtube.com/watch?v=RBumgq5yVrA"
}

# -------------------------
# UI Layout
# -------------------------
st.markdown('<div class="glass-card">', unsafe_allow_html=True)

st.markdown('<div class="title-text">Mood-Based Music Recommender 🎧</div>', unsafe_allow_html=True)
st.markdown(
    '<div class="subtitle-text">Let your face choose the music — detect your mood, '
    'wait for 30 seconds, then get a personalized song suggestion.</div>',
    unsafe_allow_html=True,
)

st.markdown(
    '<div style="text-align:center; margin-bottom: 16px;">'
    '<span class="pulse-dot"></span>'
    '<span style="font-size:14px; color:#9ca3af;">Camera active • Look at the camera and take a photo</span>'
    '</div>',
    unsafe_allow_html=True,
)

# -------------------------
# Camera Input
# -------------------------
image_data = st.camera_input("Capture your face", help="Click on 'Take Photo' to capture your emotion.")

st.markdown("---")

col1, col2 = st.columns([1, 1])

with col1:
    analyze_btn = st.button("⚡ Analyze My Mood", use_container_width=True)

with col2:
    st.write("")

status_placeholder = st.empty()
emotion_placeholder = st.empty()
countdown_placeholder = st.empty()
song_placeholder = st.empty()
progress_placeholder = st.empty()

# -------------------------
# Helper: Predict Emotion
# -------------------------
def predict_emotion_from_image(pil_img):
    # Convert PIL to OpenCV format
    rgb_img = np.array(pil_img)  # RGB
    gray = cv2.cvtColor(rgb_img, cv2.COLOR_RGB2GRAY)

    faces = face_cascade.detectMultiScale(gray, 1.3, 5)

    if len(faces) == 0:
        return None, rgb_img

    # Choose the largest face
    x, y, w, h = max(faces, key=lambda f: f[2] * f[3])

    face = rgb_img[y:y + h, x:x + w]
    face = cv2.resize(face, (IMG_SIZE, IMG_SIZE))
    face = face.astype("float32") / 255.0
    face = np.expand_dims(face, axis=0)

    pred = model.predict(face)[0][0]
    emotion = "happy" if pred < 0.5 else "sad"

    # Draw rectangle and label on image
    cv2.rectangle(rgb_img, (x, y), (x + w, y + h), (34, 197, 94), 2)
    cv2.putText(
        rgb_img,
        emotion.upper(),
        (x, y - 10),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.9,
        (255, 255, 255),
        2,
    )

    return emotion, rgb_img

# -------------------------
# Main Logic
# -------------------------
if analyze_btn:
    if image_data is None:
        status_placeholder.warning("📷 Please capture an image from the camera first.")
    else:
        status_placeholder.info("🔍 Analyzing your mood...")
        pil_image = Image.open(image_data)

        emotion, annotated_img = predict_emotion_from_image(pil_image)

        if emotion is None:
            status_placeholder.error("😕 No face detected. Please try again with your face clearly visible.")
        else:
            # Show detected image with box
            st.image(annotated_img, caption=f"Detected Emotion: {emotion.upper()}", use_column_width=True)

            # Pretty emotion badge
            badge_class = "emotion-happy" if emotion == "happy" else "emotion-sad"
            emotion_placeholder.markdown(
                f'<div class="emotion-badge {badge_class}">You look {emotion} 💫</div>',
                unsafe_allow_html=True
            )

            status_placeholder.success("✅ Mood detected successfully! Countdown started...")

            # 30-second countdown with progress bar
            WAIT_TIME = 10
            progress_bar = progress_placeholder.progress(0)

            for remaining in range(WAIT_TIME, 0, -1):
                countdown_placeholder.markdown(
                    f'<div class="countdown-text">🎵 Recommending song in <b>{remaining} seconds</b>...</div>',
                    unsafe_allow_html=True,
                )
                progress_bar.progress(int(((WAIT_TIME - remaining + 1) / WAIT_TIME) * 100))
                time.sleep(1)

            countdown_placeholder.markdown(
                '<div class="countdown-text">✨ Time\'s up! Your song is ready.</div>',
                unsafe_allow_html=True,
            )

            song_url = emotion_to_song[emotion]

            # Show song link
            song_placeholder.markdown(
                f'<div class="song-link">👉 Recommended for your mood: '
                f'<a href="{song_url}" target="_blank">Click here to play your {emotion} song</a></div>',
                unsafe_allow_html=True,
            )

            # Try to auto-open song (works in local environment)
            try:
                webbrowser.open(song_url)
            except Exception:
                pass

st.markdown("</div>", unsafe_allow_html=True)
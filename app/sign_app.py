"""
ASL Recognition — Streamlit Deployment App
============================================
Author      : [Your Name]
Project     : Real-time ASL Recognition & Translation
Description : Unified Streamlit web app that loads both the
              alphabet model and signs model, routes incoming
              frames to the correct model, and outputs text
              and voice translation in real time.

File structure expected:
    app/
    └── app.py              ← this file

    models/
    ├── alphabet_best.h5    ← trained alphabet model
    ├── signs_model.h5       ← trained signs model
    ├── alphabet_scaler.pkl ← fitted StandardScaler (alphabet)
    ├── signs_scaler.pkl    ← fitted StandardScaler (signs)
    ├── alphabet_encoder.pkl← fitted LabelEncoder (alphabet)

Run with:
    streamlit run app/app.py
"""

import cv2
import numpy as np
import mediapipe as mp
import tensorflow as tf
import streamlit as st
import pickle
import os
import threading
import pyttsx3
from collections import deque


# ─────────────────────────────────────────────
#  PAGE CONFIGURATION
# ─────────────────────────────────────────────

st.set_page_config(
    page_title  = "ASL Recognition",
    page_icon   = "🤟",
    layout      = "wide",
    initial_sidebar_state = "expanded"
)


# ─────────────────────────────────────────────
#  PATHS
# ─────────────────────────────────────────────

BASE_DIR        = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
MODELS_DIR      = os.path.join(BASE_DIR, 'models')

ALPHABET_MODEL  = os.path.join(MODELS_DIR, 'alphabet_best.h5')
SIGNS_MODEL     = os.path.join(MODELS_DIR, 'sign_model.h5')
ALPHA_SCALER    = os.path.join(MODELS_DIR, 'alphabet_scaler.pkl')
SIGNS_SCALER    = os.path.join(MODELS_DIR, 'scaler.pkl')
ALPHA_ENCODER   = os.path.join(MODELS_DIR, 'alphabet_label_encoder.pkl')


# ─────────────────────────────────────────────
#  SEQUENCE SETTINGS — must match training
# ─────────────────────────────────────────────

ALPHA_SEQ_LEN   = 15    # frames per alphabet sequence
SIGNS_SEQ_LEN   = 30    # frames per signs sequence
ALPHA_FEATURES  = 126    # right hand only: 21 × 3
SIGNS_FEATURES  = 1662  # holistic: pose + face + both hands

MOTION_THRESHOLD = 0.02  # landmark displacement to detect dynamic sign


# ─────────────────────────────────────────────
#  MEDIAPIPE SETUP
# ─────────────────────────────────────────────

mp_holistic    = mp.solutions.holistic
mp_hands       = mp.solutions.hands
mp_drawing     = mp.solutions.drawing_utils


# ─────────────────────────────────────────────
#  FUNCTION 1 — Load Models & Scalers
# ─────────────────────────────────────────────

@st.cache_resource
def load_models():
    resources = {}

    # ── Alphabet scaler
    with open('models/alphabet_scaler.pkl', 'rb') as f:
        alpha_pkg = pickle.load(f)

    # Unpack whether it's a dict or a plain scaler
    if isinstance(alpha_pkg, dict):
        resources['alpha_scaler'] = alpha_pkg['scaler']   # ← unpack here
    else:
        resources['alpha_scaler'] = alpha_pkg

    # ── Signs scaler
    with open('models/scaler.pkl', 'rb') as f:
        signs_pkg = pickle.load(f)

    if isinstance(signs_pkg, dict):
        resources['signs_scaler'] = signs_pkg['scaler']   # ← unpack here
    else:
        resources['signs_scaler'] = signs_pkg

    # ── Models and encoders (unchanged)
    resources['alphabet_model'] = tf.keras.models.load_model('models/alphabet_best.h5')
    resources['signs_model']    = tf.keras.models.load_model('models/sign_model.h5')

    with open('models/alphabet_label_encoder.pkl', 'rb') as f:
        resources['alpha_encoder'] = pickle.load(f)


    return resources


# ─────────────────────────────────────────────
#  FUNCTION 2 — MediaPipe Detection
# ─────────────────────────────────────────────

def mediapipe_detection(frame, model):
    """
    Run MediaPipe detection on one frame.

    Args:
        frame: BGR image (numpy array)
        model: MediaPipe Holistic or Hands model

    Returns:
        frame (BGR), results
    """
    frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    frame.flags.writeable = False
    results = model.process(frame)
    frame.flags.writeable = True
    frame = cv2.cvtColor(frame, cv2.COLOR_RGB2BGR)
    return frame, results


# ─────────────────────────────────────────────
#  FUNCTION 3 — Draw Landmarks
# ─────────────────────────────────────────────

def draw_landmarks(frame, results):
    """
    Draw pose, face, and hand landmarks on the frame.

    Args:
        frame  : BGR image
        results: MediaPipe Holistic results
    """
    # Face mesh (subtle)
    if results.face_landmarks:
        mp_drawing.draw_landmarks(
            frame, results.face_landmarks,
            mp_holistic.FACEMESH_CONTOURS,
            mp_drawing.DrawingSpec(color=(80, 110, 10),  thickness=1, circle_radius=1),
            mp_drawing.DrawingSpec(color=(80, 200, 80),  thickness=1, circle_radius=1)
        )

    # Pose
    if results.pose_landmarks:
        mp_drawing.draw_landmarks(
            frame, results.pose_landmarks,
            mp_holistic.POSE_CONNECTIONS,
            mp_drawing.DrawingSpec(color=(80, 22, 10),   thickness=2, circle_radius=3),
            mp_drawing.DrawingSpec(color=(80, 44, 121),  thickness=2, circle_radius=1)
        )

    # Right hand (yellow — dominant ASL hand)
    if results.right_hand_landmarks:
        mp_drawing.draw_landmarks(
            frame, results.right_hand_landmarks,
            mp_holistic.HAND_CONNECTIONS,
            mp_drawing.DrawingSpec(color=(0, 200, 255),  thickness=2, circle_radius=5),
            mp_drawing.DrawingSpec(color=(0, 160, 200),  thickness=2, circle_radius=2)
        )

    # Left hand (orange)
    if results.left_hand_landmarks:
        mp_drawing.draw_landmarks(
            frame, results.left_hand_landmarks,
            mp_holistic.HAND_CONNECTIONS,
            mp_drawing.DrawingSpec(color=(255, 100, 50), thickness=2, circle_radius=5),
            mp_drawing.DrawingSpec(color=(200, 70,  30), thickness=2, circle_radius=2)
        )

    return frame


# ─────────────────────────────────────────────
#  FUNCTION 4 — Extract Alphabet Keypoints
#               Right hand only — 63 values
# ─────────────────────────────────────────────

def extract_keypoints_alphabet(results):
    """
    Extract BOTH hand landmarks — 126 values.
    This matches how the training notebook extracted features.

    Left hand  : 21 × 3 = 63  [index 0:63]
    Right hand : 21 × 3 = 63  [index 63:126]
    Total      : 126
    """
    lh = np.zeros(21 * 3)
    rh = np.zeros(21 * 3)

    if results.left_hand_landmarks:
        lh = np.array(
            [[lm.x, lm.y, lm.z]
             for lm in results.left_hand_landmarks.landmark]
        ).flatten()

    if results.right_hand_landmarks:
        rh = np.array(
            [[lm.x, lm.y, lm.z]
             for lm in results.right_hand_landmarks.landmark]
        ).flatten()

    return np.concatenate([lh, rh])   # shape: (126,)


# ─────────────────────────────────────────────
#  FUNCTION 5 — Extract Signs Keypoints
#               Full holistic — 1662 values
# ─────────────────────────────────────────────

def extract_keypoints_signs(results):
    """
    Extract FULL holistic landmarks for signs model.

    Signs involve hand, face (facial grammar), and pose
    (arm trajectory) — all are needed for accurate recognition.

    Breakdown:
        Pose       : 33 × 4 = 132
        Face       : 468 × 3 = 1404
        Left hand  : 21 × 3 = 63
        Right hand : 21 × 3 = 63
        Total      : 1662

    Returns:
        np.ndarray shape (1662,)
    """
    pose = np.array(
        [[lm.x, lm.y, lm.z, lm.visibility]
         for lm in results.pose_landmarks.landmark]
    ).flatten() if results.pose_landmarks else np.zeros(33 * 4)

    face = np.array(
        [[lm.x, lm.y, lm.z]
         for lm in results.face_landmarks.landmark]
    ).flatten() if results.face_landmarks else np.zeros(468 * 3)

    lh = np.array(
        [[lm.x, lm.y, lm.z]
         for lm in results.left_hand_landmarks.landmark]
    ).flatten() if results.left_hand_landmarks else np.zeros(21 * 3)

    rh = np.array(
        [[lm.x, lm.y, lm.z]
         for lm in results.right_hand_landmarks.landmark]
    ).flatten() if results.right_hand_landmarks else np.zeros(21 * 3)

    return np.concatenate([pose, face, lh, rh])   # (1662,)


# ─────────────────────────────────────────────
#  FUNCTION 6 — Motion Detection (Smart Router)
# ─────────────────────────────────────────────

def motion_detected(frame_buffer):
    """
    Detect whether significant hand motion is present
    in the recent frame buffer.

    Compares the right-hand wrist position (landmark 0)
    between the first and last frames in the buffer.
    Displacement above MOTION_THRESHOLD → dynamic sign.

    Args:
        frame_buffer: deque of recent keypoint arrays

    Returns:
        bool: True if motion detected (route to signs model)
    """
    if len(frame_buffer) < 2:
        return False

    # Extract right-hand wrist x,y from first and last frames
    # Right hand starts at index 1404+132=1536 in signs keypoints
    # But we check against alpha keypoints (63,) for simplicity
    first = np.array(frame_buffer[0])
    last  = np.array(frame_buffer[-1])

    # Check first 3 values (right-hand wrist x,y,z)
    displacement = np.linalg.norm(last[:3] - first[:3])
    return displacement > MOTION_THRESHOLD


# ─────────────────────────────────────────────
#  FUNCTION 7 — Scale & Predict
# ─────────────────────────────────────────────

def predict_sign(sequence, model, scaler, encoder, n_features):
    """
    Scale a sequence and run model prediction.

    Args:
        sequence  (list) : list of keypoint arrays (one per frame)
        model            : loaded Keras model
        scaler           : fitted StandardScaler
        encoder          : fitted LabelEncoder
        n_features  (int): 63 for alphabet, 1662 for signs

    Returns:
        str  : predicted class label
        float: confidence (0–1)
    """
    if model is None:
        return 'Model not loaded', 0.0

    seq_array = np.array(sequence)   # (seq_len, n_features)
    n_frames  = seq_array.shape[0]

    # Scale — apply same transform as training
    seq_flat   = seq_array.reshape(1, n_frames * n_features)
    seq_scaled = scaler.transform(seq_flat)
    seq_3d     = seq_scaled.reshape(1, n_frames, n_features)

    # Predict
    pred_probs  = model.predict(seq_3d, verbose=0)[0]
    pred_idx    = np.argmax(pred_probs)
    confidence  = float(pred_probs[pred_idx])
    label       = encoder.classes_[pred_idx]

    return label, confidence


# ─────────────────────────────────────────────
#  FUNCTION 8 — Text to Speech (background thread)
# ─────────────────────────────────────────────

def speak(text, rate=150):
    """
    Convert text to speech in a background thread.
    Runs in a separate thread so it does not block the camera loop.

    Args:
        text (str): Word or phrase to speak
        rate (int): Speech rate (words per minute)
    """
    def _speak():
        try:
            engine = pyttsx3.init()
            engine.setProperty('rate', rate)
            engine.say(text)
            engine.runAndWait()
            engine.stop()
        except Exception:
            pass   # silently fail if TTS unavailable

    thread = threading.Thread(target=_speak, daemon=True)
    thread.start()


# ─────────────────────────────────────────────
#  FUNCTION 9 — Draw HUD on Frame
# ─────────────────────────────────────────────

def draw_hud(frame, mode, prediction, confidence, sentence):
    """
    Draw on-screen HUD showing current mode, prediction,
    confidence, and running sentence.

    Args:
        frame      : BGR image
        mode  (str): 'ALPHABET' or 'SIGNS'
        prediction : current predicted label
        confidence : prediction confidence (0–1)
        sentence   : current assembled sentence string
    """
    h, w = frame.shape[:2]

    # Top bar
    cv2.rectangle(frame, (0, 0), (w, 70), (30, 30, 30), -1)

    # Mode badge
    mode_color = (0, 200, 255) if mode == 'ALPHABET' else (255, 100, 50)
    cv2.rectangle(frame, (10, 10), (160, 38), mode_color, -1)
    cv2.putText(frame, mode, (18, 30),
                cv2.FONT_HERSHEY_SIMPLEX, 0.55, (20, 20, 20), 2)

    # Prediction and confidence
    conf_pct = f'{confidence * 100:.0f}%'
    cv2.putText(frame, f'{prediction}  ({conf_pct})', (175, 32),
                cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 255), 2)

    # Confidence bar
    bar_filled = int(confidence * 300)
    cv2.rectangle(frame, (10, 45), (310, 60), (60, 60, 60), -1)
    bar_color = (0, 220, 80) if confidence > 0.7 else (0, 165, 255)
    cv2.rectangle(frame, (10, 45), (10 + bar_filled, 60), bar_color, -1)

    # Running sentence at bottom
    cv2.rectangle(frame, (0, h - 40), (w, h), (20, 20, 20), -1)
    display_sentence = sentence[-60:] if len(sentence) > 60 else sentence
    cv2.putText(frame, display_sentence, (10, h - 12),
                cv2.FONT_HERSHEY_SIMPLEX, 0.65, (200, 255, 200), 2)

    return frame


# ─────────────────────────────────────────────
#  MAIN STREAMLIT APP
# ─────────────────────────────────────────────

def main():

    # ── Sidebar
    st.sidebar.title("ASL Recognition")
    st.sidebar.markdown("---")

    # Load models
    resources = load_models()

    st.sidebar.markdown("### ⚙️ Settings")
    voice_on      = st.sidebar.toggle("🔊 Voice output", value=True)
    speech_rate   = st.sidebar.slider("Speech rate", 100, 200, 150, 10)
    confidence_th = st.sidebar.slider("Confidence threshold", 0.0, 1.0, 0.7, 0.05)
    buffer_size   = st.sidebar.slider("Smoothing buffer", 10, 50, 30, 5)
    confirm_th    = st.sidebar.slider("Confirm after N frames", 5, 20, 10, 1)

    st.sidebar.markdown("---")
    st.sidebar.markdown("### 🎮 Controls")
    start_btn = st.sidebar.button("▶  Start camera", type="primary",
                                   use_container_width=True)
    stop_btn  = st.sidebar.button("⏹  Stop camera",
                                   use_container_width=True)
    clear_btn = st.sidebar.button("🗑  Clear sentence",
                                   use_container_width=True)

    st.sidebar.markdown("---")
    st.sidebar.markdown(
        "**How to use:**\n"
        "1. Click **Start camera**\n"
        "2. Sign a letter or sign\n"
        "3. Hold the sign steady to confirm\n"
        "4. Click **Stop camera** when done"
    )

    # ── Main area
    st.title("Real-time ASL Recognition & Translation")
    st.markdown("Recognises **26 ASL alphabet letters** (right hand) "
                "and **10 common ASL signs** (both hands + face + pose).")

    col1, col2 = st.columns([3, 1])

    with col1:
        frame_placeholder = st.empty()

    with col2:
        st.markdown("### 📝 Translation")
        sentence_display   = st.empty()
        prediction_display = st.empty()
        mode_display       = st.empty()
        st.markdown("---")
        st.markdown("### 📊 Stats")
        stats_display = st.empty()

    # ── Session state
    if 'sentence'    not in st.session_state:
        st.session_state.sentence = ""
    if 'running'     not in st.session_state:
        st.session_state.running = False
    if 'word_count'  not in st.session_state:
        st.session_state.word_count = 0

    if start_btn:
        st.session_state.running = True
    if stop_btn:
        st.session_state.running = False
    if clear_btn:
        st.session_state.sentence   = ""
        st.session_state.word_count = 0

    # ── Camera loop
    if st.session_state.running:

        # Buffers
        alpha_buffer  = deque(maxlen=ALPHA_SEQ_LEN)
        signs_buffer  = deque(maxlen=SIGNS_SEQ_LEN)
        predictions   = deque(maxlen=buffer_size)
        motion_buffer = deque(maxlen=10)

        cap = cv2.VideoCapture(0)

        if not cap.isOpened():
            st.error("Cannot open webcam. Check device connection.")
            st.session_state.running = False
            return

        with mp_holistic.Holistic(
            min_detection_confidence=0.5,
            min_tracking_confidence=0.5
        ) as holistic:

            while st.session_state.running:

                ret, frame = cap.read()
                if not ret:
                    st.warning("Camera read failed.")
                    break

                # ── Run MediaPipe
                frame, results = mediapipe_detection(frame, holistic)
                frame = draw_landmarks(frame, results)

                # ── Extract keypoints for both models
                alpha_kp = extract_keypoints_alphabet(results)
                signs_kp = extract_keypoints_signs(results)

                alpha_buffer.append(alpha_kp)
                signs_buffer.append(signs_kp)
                motion_buffer.append(alpha_kp)

                # ── Smart routing — decide which model to use
                is_dynamic = motion_detected(motion_buffer)
                mode       = 'SIGNS' if is_dynamic else 'ALPHABET'

                # ── Predict when buffer is full
                prediction = ''
                confidence = 0.0

                if mode == 'ALPHABET' and len(alpha_buffer) == ALPHA_SEQ_LEN:
                    prediction, confidence = predict_sign(
                        list(alpha_buffer),
                        resources.get('alphabet_model'),
                        resources.get('alpha_scaler'),
                        resources.get('alpha_encoder'),
                        ALPHA_FEATURES
                    )

                elif mode == 'SIGNS' and len(signs_buffer) == SIGNS_SEQ_LEN:
                    prediction, confidence = predict_sign(
                        list(signs_buffer),
                        resources.get('signs_model'),
                        resources.get('signs_scaler'),
                        resources.get('signs_encoder'),
                        SIGNS_FEATURES
                    )

                # ── Smoothing buffer vote
                if prediction and confidence >= confidence_th:
                    predictions.append(prediction)

                    if predictions.count(prediction) >= confirm_th:
                        current_sentence = st.session_state.sentence
                        last_word = current_sentence.strip().split()[-1] \
                            if current_sentence.strip() else ''

                        # Only add if different from last word
                        if prediction != last_word:
                            st.session_state.sentence += prediction + ' '
                            st.session_state.word_count += 1

                            if voice_on:
                                speak(prediction, rate=speech_rate)

                # ── Draw HUD on frame
                frame = draw_hud(
                    frame, mode,
                    prediction or '—',
                    confidence,
                    st.session_state.sentence
                )

                # ── Display frame in Streamlit
                frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                frame_placeholder.image(frame_rgb, channels='RGB',
                                         use_column_width=True)

                # ── Update side panel
                sentence_display.markdown(
                    f"**{st.session_state.sentence or '_Start signing..._'}**"
                )
                prediction_display.metric("Current", prediction or "—",
                                           f"{confidence*100:.0f}% confidence")
                mode_display.info(f"Mode: **{mode}**")
                stats_display.markdown(
                    f"Words recognised: **{st.session_state.word_count}**"
                )

                # ── Check stop button each frame
                if stop_btn:
                    break

        cap.release()
        frame_placeholder.empty()

    else:
        # ── Idle state
        frame_placeholder.markdown(
            """
            <div style='text-align:center; padding:80px 0;
                        background:#1a1a1a; border-radius:12px;
                        color:#888; font-size:18px;'>
                📷 Click <strong>Start camera</strong> in the sidebar to begin
            </div>
            """,
            unsafe_allow_html=True
        )
        sentence_display.markdown(
            f"**{st.session_state.sentence or '_No translation yet_'}**"
        )


# ─────────────────────────────────────────────
#  ENTRY POINT
# ─────────────────────────────────────────────

if __name__ == '__main__':
    main()

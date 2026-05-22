import cv2
import numpy as np
import time
import os
import random
from collections import deque
import mediapipe as mp
from tensorflow.keras.models import load_model

# =========================
# LOAD MODEL
# =========================
model = load_model("best_gender_model_v2.h5")

# =========================
# LOAD ADS
# =========================
def load_ads(folder):
    ads = []
    if not os.path.exists(folder):
        print(f"[WARNING] Folder not found: {folder}")
        return ads
    for file in os.listdir(folder):
        path = os.path.join(folder, file)
        img = cv2.imread(path)
        if img is not None:
            img = cv2.resize(img, (640, 480))
            ads.append(img)
    return ads

male_ads    = load_ads("ads/male-ads")
female_ads  = load_ads("ads/female-ads")
default_ads = load_ads("ads/default-ads")
mixed_ads   = load_ads("ads/mixed-ads")

def get_random_ad(ad_list, fallback=None):
    if ad_list:
        return random.choice(ad_list)
    if fallback:
        return random.choice(fallback) if fallback else None
    return None

# =========================
# SMOOTHING SYSTEM
# =========================
# Keeps last N predictions per face slot and votes on the majority
# This stops the Male/Female/Male/Female flickering completely

SMOOTH_WINDOW = 10  # number of recent predictions to average over
CONFIDENCE_THRESHOLD = 0.60  # ignore predictions below this confidence

# We use a deque per face slot (max 5 faces at once)
MAX_FACES = 5
prediction_buffers = [deque(maxlen=SMOOTH_WINDOW) for _ in range(MAX_FACES)]

def smooth_prediction(face_index, raw_score):
    """
    Add raw sigmoid score to buffer and return smoothed label.
    raw_score: float 0-1 (0=Male, 1=Female)
    """
    buf = prediction_buffers[face_index]

    # Only add if confidence is high enough (far from 0.5)
    confidence = abs(raw_score - 0.5) * 2  # 0 = uncertain, 1 = very confident
    if confidence >= CONFIDENCE_THRESHOLD - 0.5:  # always add but weight later
        buf.append(raw_score)

    if len(buf) == 0:
        return "Unknown", 0.0

    avg_score = np.mean(buf)
    label = "Female" if avg_score >= 0.5 else "Male"
    confidence = abs(avg_score - 0.5) * 2  # 0-1 scale

    return label, confidence

def reset_buffer(face_index):
    prediction_buffers[face_index].clear()

# =========================
# GENDER PREDICTION
# =========================
def predict_gender_raw(face_img):
    face_rgb = cv2.cvtColor(face_img, cv2.COLOR_BGR2RGB)
    
    # Resize to bigger first then center crop — mimics portrait style
    img = cv2.resize(face_rgb, (200, 200))  # upscale
    margin = 20
    img = img[margin:200-margin, margin:200-margin]  # center crop
    img = cv2.resize(img, (160, 160))  # back to model size
    
    img = img.astype("float32") / 255.0
    img = np.expand_dims(img, axis=0)
    score = model.predict(img, verbose=0)[0][0]
    return float(score)

# =========================
# AUDIENCE ANALYSIS
# =========================
def analyze_audience(gender_list):
    if not gender_list:
        return "default", 0, 0

    valid = [g for g in gender_list if g != "Unknown"]
    if not valid:
        return "default", 0, 0

    total    = len(valid)
    n_male   = valid.count("Male")
    n_female = valid.count("Female")

    if n_male == total:
        category = "male"
    elif n_female == total:
        category = "female"
    elif n_male > n_female:
        category = "male"
    elif n_female > n_male:
        category = "female"
    else:
        category = "mixed"

    return category, n_male, n_female

# =========================
# STATE
# =========================
current_ad           = None
last_ad_change       = 0
AD_INTERVAL          = 5

prev_time            = time.time()
last_prediction_time = 0
PRED_INTERVAL        = 0.3   # predict every 0.3s (feeds the buffer faster)

last_seen_time       = time.time()
DEFAULT_TIMEOUT      = 3

face_predictions     = []  # smoothed labels

# Track how many faces were seen last frame
# to reset buffers when face count changes
last_face_count      = 0

# =========================
# CAMERA + MEDIAPIPE
# =========================
cap = cv2.VideoCapture(0)
mp_face_detection = mp.solutions.face_detection
face_detection = mp_face_detection.FaceDetection(
    model_selection=0, min_detection_confidence=0.6
)

# =========================
# MAIN LOOP
# =========================
while True:
    ret, frame = cap.read()
    if not ret:
        break

    now = time.time()
    ih, iw, _ = frame.shape

    rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    results   = face_detection.process(rgb_frame)

    faces_scaled = []
    if results.detections:
        for detection in results.detections:
            bboxC = detection.location_data.relative_bounding_box
            x = int(bboxC.xmin * iw)
            y = int(bboxC.ymin * ih)
            w = int(bboxC.width  * iw)
            h = int(bboxC.height * ih)
            faces_scaled.append((x, y, w, h))

    # ─────────────────────────────────────────────
    # FACE(S) DETECTED
    # ─────────────────────────────────────────────
    if faces_scaled:
        last_seen_time = now

        # Reset buffers if number of faces changed
        if len(faces_scaled) != last_face_count:
            for i in range(MAX_FACES):
                reset_buffer(i)
        last_face_count = len(faces_scaled)

        do_predict = (now - last_prediction_time) > PRED_INTERVAL
        current_predictions = []

        for i, (x, y, w, h) in enumerate(faces_scaled[:MAX_FACES]):
            # Padded crop
            pad_top    = 40
            pad_bottom = 80  # extra bottom padding for better chin/neck visibility
            pad_left   = 40
            pad_right  = 40
            y1 = max(0, y - pad_top)
            y2 = min(ih, y + h + pad_bottom)
            x1 = max(0, x - pad_left)
            x2 = min(iw, x + w + pad_right)
            face_img = frame[y1:y2, x1:x2]

            if face_img.size == 0:
                continue

            # Get raw prediction and feed into smoother
            if do_predict:
                raw_score = predict_gender_raw(face_img)
                label, confidence = smooth_prediction(i, raw_score)
            else:
                # Reuse smoothed result without new prediction
                buf = prediction_buffers[i]
                if len(buf) > 0:
                    avg_score  = np.mean(buf)
                    label      = "Female" if avg_score >= 0.5 else "Male"
                    confidence = abs(avg_score - 0.5) * 2
                else:
                    label, confidence = "Unknown", 0.0

            current_predictions.append(label)

            # Draw box
            if label == "Male":
                color = (0, 255, 0)       # green
            elif label == "Female":
                color = (255, 0, 255)     # magenta
            else:
                color = (128, 128, 128)   # gray = uncertain

            cv2.rectangle(frame, (x, y), (x + w, y + h), color, 2)

            # Label with confidence bar
            conf_pct = int(confidence * 100)
            display  = f"{label} ({conf_pct}%)" if label != "Unknown" else "..."
            cv2.putText(frame, display, (x, y - 10),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.8, color, 2)

            # Small confidence bar under the name
            bar_w = int(w * confidence)
            cv2.rectangle(frame, (x, y - 5), (x + bar_w, y), color, -1)

        if do_predict:
            face_predictions     = current_predictions
            last_prediction_time = now

        # ── Audience analysis ────────────────────
        category, n_male, n_female = analyze_audience(face_predictions)
        total_faces = len([g for g in face_predictions if g != "Unknown"])

        # ── Pick ad ──────────────────────────────
        if now - last_ad_change > AD_INTERVAL:
            if category == "male":
                current_ad = get_random_ad(male_ads, default_ads)
            elif category == "female":
                current_ad = get_random_ad(female_ads, default_ads)
            elif category == "mixed":
                current_ad = get_random_ad(mixed_ads or default_ads, default_ads)
            else:
                current_ad = get_random_ad(default_ads)
            last_ad_change = now

        # ── HUD ──────────────────────────────────
        cv2.rectangle(frame, (0, ih - 60), (iw, ih), (20, 20, 20), -1)
        stats_text = (
            f"Faces: {total_faces}  |  "
            f"Male: {n_male}  Female: {n_female}  |  "
            f"Audience: {category.upper()}  |  "
            f"Buffer: {len(prediction_buffers[0])}/{SMOOTH_WINDOW}"
        )
        cv2.putText(frame, stats_text, (10, ih - 20),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.55, (200, 200, 200), 1)

    # ─────────────────────────────────────────────
    # NO FACE DETECTED
    # ─────────────────────────────────────────────
    else:
        face_predictions = []
        last_face_count  = 0

        # Reset all buffers when no face visible
        for i in range(MAX_FACES):
            reset_buffer(i)

        if now - last_seen_time > DEFAULT_TIMEOUT:
            if now - last_ad_change > AD_INTERVAL:
                current_ad = get_random_ad(default_ads)
                last_ad_change = now

        cv2.rectangle(frame, (0, ih - 60), (iw, ih), (20, 20, 20), -1)
        cv2.putText(frame, "No face detected — showing default ads",
                    (10, ih - 20), cv2.FONT_HERSHEY_SIMPLEX,
                    0.6, (100, 100, 255), 1)

    # ─────────────────────────────────────────────
    # SHOW AD WINDOW
    # ─────────────────────────────────────────────
    if current_ad is not None:
        cv2.imshow("Ad Screen", current_ad)

    # ─────────────────────────────────────────────
    # FPS
    # ─────────────────────────────────────────────
    fps = 1 / (now - prev_time + 1e-9)
    prev_time = now
    cv2.putText(frame, f"FPS: {int(fps)}", (10, 30),
                cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 255), 2)

    cv2.imshow("Smart Ads System", frame)

    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

# =========================
# CLEAN EXIT
# =========================
cap.release()
cv2.destroyAllWindows()
face_detection.close()
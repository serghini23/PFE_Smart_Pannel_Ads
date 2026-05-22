"""
detection_service.py
────────────────────
Smart Ads — Python Detection Service

Flow:
  Camera frame
    → MediaPipe face detection
    → Smoothed gender prediction (MobileNetV2 model)
    → Audience analysis (MALE / FEMALE / MIXED / DEFAULT)
    → HTTP POST to Spring Boot only when category CHANGES
    → Spring Boot selects an ad, rotates automatically using durationSeconds
    → Display app shows the ad

Environment variables (optional):
  BACKEND_URL     http://localhost:8080
  MODEL_PATH      best_gender_model_v2.h5
  CAMERA_INDEX    0
"""

import os
import sys
import time
import signal
import logging
import threading
from collections import deque

import cv2
import numpy as np
import requests
import mediapipe as mp
from tensorflow.keras.models import load_model

# ── Logging ───────────────────────────────────────────────────────────────────
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    datefmt="%H:%M:%S",
)
log = logging.getLogger("detection")

# ── Config ────────────────────────────────────────────────────────────────────
BACKEND_URL  = os.environ.get("BACKEND_URL",  "http://localhost:8080")
MODEL_PATH   = os.environ.get("MODEL_PATH",   "best_gender_model_v2.h5")
CAMERA_INDEX = int(os.environ.get("CAMERA_INDEX", "0"))

DETECT_ENDPOINT = f"{BACKEND_URL}/api/v1/detect"

# ── Hardcoded detection settings (no longer fetched from backend) ─────────────
DETECTION_INTERVAL_MS  = 300    # how often to run gender prediction (ms)
SMOOTH_WINDOW          = 10     # number of predictions to average
CONFIDENCE_THRESHOLD   = 0.60   # minimum confidence to accept a label
DEFAULT_TIMEOUT_S      = 3      # seconds with no face before posting DEFAULT

# ── Graceful shutdown ─────────────────────────────────────────────────────────
_stop_event = threading.Event()

def _handle_signal(signum, frame):
    log.info("Signal %s received — shutting down...", signum)
    _stop_event.set()

signal.signal(signal.SIGTERM, _handle_signal)
signal.signal(signal.SIGINT,  _handle_signal)

# ── Model ─────────────────────────────────────────────────────────────────────
log.info("Loading model: %s", MODEL_PATH)
try:
    model = load_model(MODEL_PATH)
    log.info("Model loaded OK")
except Exception as exc:
    log.critical("Cannot load model '%s': %s", MODEL_PATH, exc)
    sys.exit(1)

IMG_SIZE = 160

def predict_gender_raw(face_bgr: np.ndarray) -> float:
    """Returns raw sigmoid score: 0.0 = Male, 1.0 = Female."""
    face_rgb = cv2.cvtColor(face_bgr, cv2.COLOR_BGR2RGB)
    img = cv2.resize(face_rgb, (200, 200))
    m   = 20
    img = img[m:200-m, m:200-m]
    img = cv2.resize(img, (IMG_SIZE, IMG_SIZE))
    img = img.astype("float32") / 255.0
    img = np.expand_dims(img, 0)
    return float(model.predict(img, verbose=0)[0][0])

# ── Smoothing buffers ─────────────────────────────────────────────────────────
MAX_FACES = 5
_buffers: list[deque] = [deque(maxlen=SMOOTH_WINDOW) for _ in range(MAX_FACES)]

def smooth_prediction(face_idx: int, raw_score: float) -> tuple[str, float]:
    buf = _buffers[face_idx]
    buf.append(raw_score)
    avg  = float(np.mean(buf))
    conf = abs(avg - 0.5) * 2   # 0 = uncertain, 1 = very confident
    if conf < (CONFIDENCE_THRESHOLD - 0.5) * 2:
        return "Unknown", conf
    return ("Female" if avg >= 0.5 else "Male"), conf

def reset_buffers():
    for buf in _buffers:
        buf.clear()

# ── Audience analysis ─────────────────────────────────────────────────────────
def analyze_audience(labels: list[str]) -> tuple[str, int, int]:
    """
    Returns (category, n_male, n_female)
    Majority wins. Equal → MIXED. No valid faces → DEFAULT.
    """
    valid    = [l for l in labels if l != "Unknown"]
    n_male   = valid.count("Male")
    n_female = valid.count("Female")

    if not valid:
        return "DEFAULT", 0, 0
    if n_male > 0 and n_female == 0:
        return "MALE",   n_male, n_female
    if n_female > 0 and n_male == 0:
        return "FEMALE", n_male, n_female
    if n_male > n_female:
        return "MALE",   n_male, n_female
    if n_female > n_male:
        return "FEMALE", n_male, n_female
    return "MIXED", n_male, n_female

# ── Backend POST ──────────────────────────────────────────────────────────────
_last_category = None   # only POST when this changes

def post_detection(category: str, face_count: int):
    """
    POST to backend ONLY when the audience category changes.
    The backend handles all ad rotation using each ad's durationSeconds.
    """
    global _last_category

    if category == _last_category:
        return  # nothing changed, backend is already rotating ads for this category

    try:
        resp = requests.post(
            DETECT_ENDPOINT,
            json={"category": category, "faceCount": face_count},
            timeout=1.5,
        )
        if resp.status_code == 200:
            _last_category = category
            ad_id = (resp.json() or {}).get("adId", "?") if resp.text else "?"
            log.info("Category changed → %s (faces=%d) → ad_id=%s", category, face_count, ad_id)
        else:
            log.warning("Backend returned %d for detect", resp.status_code)
    except requests.exceptions.RequestException as exc:
        log.warning("Backend unreachable: %s", exc)

# ── Camera + MediaPipe ────────────────────────────────────────────────────────
log.info("Opening camera index %d ...", CAMERA_INDEX)
cap = cv2.VideoCapture(CAMERA_INDEX)
if not cap.isOpened():
    log.critical("Cannot open camera %d", CAMERA_INDEX)
    sys.exit(1)

mp_fd = mp.solutions.face_detection
face_detector = mp_fd.FaceDetection(model_selection=0, min_detection_confidence=0.6)

# ── Main loop ─────────────────────────────────────────────────────────────────
log.info("Detection loop started. Press Q in the preview window to quit.")

pred_interval_s = DETECTION_INTERVAL_MS / 1000.0
prev_time       = time.time()
last_pred_time  = 0.0
last_seen_time  = time.time()
last_face_count = 0
face_labels: list[str] = []

while not _stop_event.is_set():
    ret, frame = cap.read()
    if not ret:
        log.error("Camera read failed — retrying...")
        time.sleep(0.1)
        continue

    now    = time.time()
    ih, iw = frame.shape[:2]

    # ── Face detection ────────────────────────────────────────────────────────
    rgb     = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    results = face_detector.process(rgb)

    faces: list[tuple[int, int, int, int]] = []
    if results.detections:
        for det in results.detections:
            bb = det.location_data.relative_bounding_box
            x  = int(bb.xmin  * iw)
            y  = int(bb.ymin  * ih)
            w  = int(bb.width  * iw)
            h  = int(bb.height * ih)
            faces.append((x, y, w, h))

    # ── Faces present ─────────────────────────────────────────────────────────
    if faces:
        last_seen_time = now

        if len(faces) != last_face_count:
            reset_buffers()
        last_face_count = len(faces)

        do_predict = (now - last_pred_time) >= pred_interval_s
        current_labels: list[str] = []

        for i, (x, y, w, h) in enumerate(faces[:MAX_FACES]):
            y1 = max(0, y - 40);  y2 = min(ih, y + h + 80)
            x1 = max(0, x - 40);  x2 = min(iw, x + w + 40)
            face_img = frame[y1:y2, x1:x2]
            if face_img.size == 0:
                continue

            if do_predict:
                raw         = predict_gender_raw(face_img)
                label, conf = smooth_prediction(i, raw)
            else:
                buf = _buffers[i]
                if buf:
                    avg   = float(np.mean(buf))
                    label = "Female" if avg >= 0.5 else "Male"
                    conf  = abs(avg - 0.5) * 2
                else:
                    label, conf = "Unknown", 0.0

            current_labels.append(label)

            # Draw overlay
            color = (0, 255, 0) if label == "Male" else (255, 0, 255) if label == "Female" else (128, 128, 128)
            cv2.rectangle(frame, (x, y), (x + w, y + h), color, 2)
            display_text = f"{label} ({int(conf*100)}%)" if label != "Unknown" else "..."
            cv2.putText(frame, display_text, (x, y - 10),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.75, color, 2)
            bar_w = int(w * conf)
            cv2.rectangle(frame, (x, y - 5), (x + bar_w, y), color, -1)

        if do_predict:
            face_labels    = current_labels
            last_pred_time = now

        # ── POST only if category changed ─────────────────────────────────────
        category, n_male, n_female = analyze_audience(face_labels)
        valid_count = n_male + n_female
        post_detection(category, valid_count)

        # HUD
        cv2.rectangle(frame, (0, ih - 60), (iw, ih), (20, 20, 20), -1)
        hud = (f"Faces: {valid_count}  |  "
               f"Male: {n_male}  Female: {n_female}  |  "
               f"Audience: {category}  |  "
               f"Buffer: {len(_buffers[0])}/{SMOOTH_WINDOW}")
        cv2.putText(frame, hud, (10, ih - 20),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, (200, 200, 200), 1)

    # ── No faces ──────────────────────────────────────────────────────────────
    else:
        face_labels     = []
        last_face_count = 0
        reset_buffers()

        if now - last_seen_time > DEFAULT_TIMEOUT_S:
            post_detection("DEFAULT", 0)

        cv2.rectangle(frame, (0, ih - 60), (iw, ih), (20, 20, 20), -1)
        cv2.putText(frame, "No face detected", (10, ih - 20),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.55, (100, 100, 255), 1)

    # FPS
    fps       = 1.0 / max(now - prev_time, 1e-9)
    prev_time = now
    cv2.putText(frame, f"FPS: {int(fps)}", (10, 30),
                cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 255), 2)

    cv2.imshow("Smart Ads — Detection", frame)
    if cv2.waitKey(1) & 0xFF == ord("q"):
        break

# ── Clean exit ────────────────────────────────────────────────────────────────
log.info("Shutting down...")
cap.release()
cv2.destroyAllWindows()
face_detector.close()
log.info("Done.")
import os
import sys
import time
import signal
import logging
import threading
from collections import deque
from prometheus_client import start_http_server, Counter, Gauge

import cv2
import numpy as np
import requests
import mediapipe as mp
import tensorflow as tf
from tensorflow.keras.models import load_model

# ── Logging ───────────────────────────────────────────────────────────────────
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    datefmt="%H:%M:%S",
)
log = logging.getLogger("detection")

# ── TensorFlow GPU setup (avoid memory-grab stalls if a GPU is present) ───────
try:
    gpus = tf.config.list_physical_devices("GPU")
    for gpu in gpus:
        tf.config.experimental.set_memory_growth(gpu, True)
    if gpus:
        log.info("GPU memory growth enabled for %d device(s)", len(gpus))
except Exception as exc:
    log.warning("Could not configure GPU memory growth: %s", exc)

# ── Prometheus metrics server ─────────────────────────────────────────────────
start_http_server(8001)
log.info("Prometheus metrics server started on port 8001")

# ── Prometheus metrics ────────────────────────────────────────────────────────
FACES_GAUGE      = Gauge('smartads_faces_detected', 'Current number of faces detected')
PRED_COUNTER     = Counter('smartads_gender_predictions_total', 'Total gender predictions', ['label'])
CATEGORY_CHANGES = Counter('smartads_category_changes_total', 'Total audience category changes')
BACKEND_ERRORS   = Counter('smartads_backend_errors_total', 'Total backend POST errors')

# ── Config ────────────────────────────────────────────────────────────────────
BACKEND_URL  = os.environ.get("BACKEND_URL",  "http://localhost:8080")
MODEL_PATH   = os.environ.get("MODEL_PATH",   "best_gender_model_v2.h5")
CAMERA_INDEX = int(os.environ.get("CAMERA_INDEX", "0"))
CAM_WIDTH    = int(os.environ.get("CAM_WIDTH",  "640"))
CAM_HEIGHT   = int(os.environ.get("CAM_HEIGHT", "480"))
DETECT_SCALE = float(os.environ.get("DETECT_SCALE", "0.5"))  # downscale factor for MediaPipe input

DETECT_ENDPOINT = f"{BACKEND_URL}/api/v1/detect"

# ── Hardcoded detection settings ──────────────────────────────────────────────
DETECTION_INTERVAL_MS  = 300
SMOOTH_WINDOW          = 10
CONFIDENCE_THRESHOLD   = 0.60
DEFAULT_TIMEOUT_S      = 3
IMG_SIZE               = 160
CROP_MARGIN            = 20  # 200 - 2*20 = 160 = IMG_SIZE, so no second resize is needed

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

# Warm up the model once so the first real frame doesn't pay the
# "first call" graph-tracing tax (can be 1-2s on CPU).
try:
    _ = model(np.zeros((1, IMG_SIZE, IMG_SIZE, 3), dtype=np.float32), training=False)
    log.info("Model warmed up")
except Exception as exc:
    log.warning("Model warmup failed (non-fatal): %s", exc)

def preprocess_face(face_rgb: np.ndarray) -> np.ndarray:
    """face_rgb is already RGB (sliced from the full-frame RGB image)."""
    img = cv2.resize(face_rgb, (200, 200))
    m = CROP_MARGIN
    img = img[m:200 - m, m:200 - m]  # -> 160x160, already == IMG_SIZE
    return img.astype("float32") / 255.0

def predict_batch(face_imgs: list[np.ndarray]) -> np.ndarray:
    """One model call for all faces in the frame instead of N calls."""
    batch = np.stack(face_imgs, axis=0)
    scores = model(batch, training=False).numpy()
    return scores[:, 0]

# ── Smoothing buffers ─────────────────────────────────────────────────────────
MAX_FACES = 5
_buffers: list[deque] = [deque(maxlen=SMOOTH_WINDOW) for _ in range(MAX_FACES)]

def smooth_prediction(face_idx: int, raw_score: float) -> tuple[str, float]:
    buf = _buffers[face_idx]
    buf.append(raw_score)
    avg  = float(np.mean(buf))
    conf = abs(avg - 0.5) * 2
    if conf < (CONFIDENCE_THRESHOLD - 0.5) * 2:
        return "Unknown", conf
    return ("Female" if avg >= 0.5 else "Male"), conf

def reset_buffers():
    for buf in _buffers:
        buf.clear()

# ── Audience analysis ─────────────────────────────────────────────────────────
def analyze_audience(labels: list[str]) -> tuple[str, int, int]:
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

# ── Stage profiler ────────────────────────────────────────────────────────────
class StageProfiler:
    """
    Accumulates time spent per named stage and logs the average (ms/frame)
    every REPORT_INTERVAL_S seconds, then resets. This tells you exactly
    which stage (capture wait, mediapipe, inference, drawing, imshow) is
    actually eating your FPS budget, instead of guessing.
    """
    REPORT_INTERVAL_S = 2.0

    def __init__(self):
        self._totals: dict[str, float] = {}
        self._frame_count = 0
        self._last_report = time.time()

    def add(self, stage: str, seconds: float):
        self._totals[stage] = self._totals.get(stage, 0.0) + seconds

    def end_frame(self):
        self._frame_count += 1
        now = time.time()
        if now - self._last_report >= self.REPORT_INTERVAL_S:
            n = max(self._frame_count, 1)
            parts = ", ".join(
                f"{stage}={1000 * total / n:.1f}ms"
                for stage, total in sorted(self._totals.items(), key=lambda kv: -kv[1])
            )
            avg_fps = n / (now - self._last_report)
            log.info("PROFILE avg_fps=%.1f over %d frames | %s", avg_fps, n, parts)
            self._totals.clear()
            self._frame_count = 0
            self._last_report = now

profiler = StageProfiler()

# ── Backend POST ──────────────────────────────────────────────────────────────
_last_category = None

def post_detection(category: str, face_count: int):
    global _last_category

    if category == _last_category:
        return

    try:
        resp = requests.post(
            DETECT_ENDPOINT,
            json={"category": category, "faceCount": face_count},
            timeout=1.5,
        )
        if resp.status_code == 200:
            _last_category = category
            CATEGORY_CHANGES.inc()
            ad_id = (resp.json() or {}).get("adId", "?") if resp.text else "?"
            log.info("Category changed → %s (faces=%d) → ad_id=%s", category, face_count, ad_id)
        else:
            BACKEND_ERRORS.inc()
            log.warning("Backend returned %d for detect", resp.status_code)
    except requests.exceptions.RequestException as exc:
        BACKEND_ERRORS.inc()
        log.warning("Backend unreachable: %s", exc)

# ── Threaded camera capture ───────────────────────────────────────────────────
class FrameGrabber:
    """
    Reads frames continuously on its own thread and always exposes the
    MOST RECENT frame. This decouples camera I/O from inference speed —
    without it, every slow model call delays the next cap.read(), frames
    queue up inside the camera driver, and the preview drifts further and
    further behind real time (the classic "laggy webcam preview" cause).
    """
    def __init__(self, index: int, width: int, height: int):
        self.cap = cv2.VideoCapture(index)
        if not self.cap.isOpened():
            log.critical("Cannot open camera %d", index)
            sys.exit(1)
        self.cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*"MJPG"))  # many USB webcams are FPS-throttled in raw YUYV mode
        self.cap.set(cv2.CAP_PROP_FRAME_WIDTH,  width)
        self.cap.set(cv2.CAP_PROP_FRAME_HEIGHT, height)
        self.cap.set(cv2.CAP_PROP_FPS, 30)
        self.cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)  # ask the driver to keep its own buffer small

        self._lock  = threading.Lock()
        self._frame = None
        self._ok    = False
        self._running = True
        self._thread = threading.Thread(target=self._loop, daemon=True)
        self._thread.start()

    def _loop(self):
        while self._running:
            ret, frame = self.cap.read()
            if ret:
                with self._lock:
                    self._frame = frame
                    self._ok = True
            else:
                time.sleep(0.01)

    def read(self):
        with self._lock:
            if not self._ok:
                return False, None
            return True, self._frame.copy()

    def release(self):
        self._running = False
        self._thread.join(timeout=1.0)
        self.cap.release()

# ── Camera + MediaPipe ────────────────────────────────────────────────────────
log.info("Opening camera index %d ...", CAMERA_INDEX)
grabber = FrameGrabber(CAMERA_INDEX, CAM_WIDTH, CAM_HEIGHT)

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
    t0 = time.time()
    ret, frame = grabber.read()
    if not ret:
        time.sleep(0.01)
        continue
    profiler.add("capture", time.time() - t0)

    now    = time.time()
    ih, iw = frame.shape[:2]

    t1 = time.time()
    rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    if DETECT_SCALE != 1.0:
        small_w = max(1, int(iw * DETECT_SCALE))
        small_h = max(1, int(ih * DETECT_SCALE))
        detect_rgb = cv2.resize(rgb, (small_w, small_h))
    else:
        detect_rgb = rgb
    # MediaPipe returns bounding boxes as fractions (0-1) of the input
    # image, so they map directly onto the full-res frame below — no
    # rescaling math needed, just use the original iw/ih.
    results = face_detector.process(detect_rgb)
    profiler.add("mediapipe", time.time() - t1)

    faces: list[tuple[int, int, int, int]] = []
    if results.detections:
        for det in results.detections:
            bb = det.location_data.relative_bounding_box
            x  = int(bb.xmin  * iw)
            y  = int(bb.ymin  * ih)
            w  = int(bb.width  * iw)
            h  = int(bb.height * ih)
            faces.append((x, y, w, h))

    if faces:
        last_seen_time = now
        FACES_GAUGE.set(len(faces))

        if len(faces) != last_face_count:
            reset_buffers()
        last_face_count = len(faces)

        do_predict = (now - last_pred_time) >= pred_interval_s
        current_labels: list[str] = []

        # Collect crops for ALL faces first, then run ONE batched model call.
        crops, crop_idx, boxes = [], [], []
        for i, (x, y, w, h) in enumerate(faces[:MAX_FACES]):
            y1 = max(0, y - 40);  y2 = min(ih, y + h + 80)
            x1 = max(0, x - 40);  x2 = min(iw, x + w + 40)
            face_rgb = rgb[y1:y2, x1:x2]  # reuse already-converted RGB frame
            if face_rgb.size == 0:
                continue
            boxes.append((i, x, y, w, h))
            if do_predict:
                crops.append(preprocess_face(face_rgb))
                crop_idx.append(i)

        raw_scores = predict_batch(crops) if (do_predict and crops) else None
        if do_predict and crops:
            t2 = time.time()
            raw_scores = predict_batch(crops)
            profiler.add("inference", time.time() - t2)
        else:
            raw_scores = None

        labels_by_idx: dict[int, tuple[str, float]] = {}
        if raw_scores is not None:
            for face_i, raw in zip(crop_idx, raw_scores):
                label, conf = smooth_prediction(face_i, float(raw))
                PRED_COUNTER.labels(label=label).inc()
                labels_by_idx[face_i] = (label, conf)

        for i, x, y, w, h in boxes:
            if i in labels_by_idx:
                label, conf = labels_by_idx[i]
            else:
                buf = _buffers[i]
                if buf:
                    avg   = float(np.mean(buf))
                    label = "Female" if avg >= 0.5 else "Male"
                    conf  = abs(avg - 0.5) * 2
                else:
                    label, conf = "Unknown", 0.0

            current_labels.append(label)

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

        category, n_male, n_female = analyze_audience(face_labels)
        valid_count = n_male + n_female
        post_detection(category, valid_count)

        cv2.rectangle(frame, (0, ih - 60), (iw, ih), (20, 20, 20), -1)
        hud = (f"Faces: {valid_count}  |  "
               f"Male: {n_male}  Female: {n_female}  |  "
               f"Audience: {category}  |  "
               f"Buffer: {len(_buffers[0])}/{SMOOTH_WINDOW}")
        cv2.putText(frame, hud, (10, ih - 20),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, (200, 200, 200), 1)

    else:
        FACES_GAUGE.set(0)
        face_labels     = []
        last_face_count = 0
        reset_buffers()

        if now - last_seen_time > DEFAULT_TIMEOUT_S:
            post_detection("DEFAULT", 0)

        cv2.rectangle(frame, (0, ih - 60), (iw, ih), (20, 20, 20), -1)
        cv2.putText(frame, "No face detected", (10, ih - 20),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.55, (100, 100, 255), 1)

    fps       = 1.0 / max(now - prev_time, 1e-9)
    prev_time = now
    cv2.putText(frame, f"FPS: {int(fps)}", (10, 30),
                cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 255), 2)

    t3 = time.time()
    cv2.imshow("Smart Ads — Detection", frame)
    key = cv2.waitKey(1) & 0xFF
    profiler.add("display", time.time() - t3)
    profiler.end_frame()
    if key == ord("q"):
        break

# ── Clean exit ────────────────────────────────────────────────────────────────
log.info("Shutting down...")
grabber.release()
cv2.destroyAllWindows()
face_detector.close()
log.info("Done.")
import cv2
import numpy as np
import time
import os
import random
import mediapipe as mp 
from tensorflow.keras.models import load_model

# =========================
# LOAD MODEL
# =========================
# Ensure this matches your best saved model filename
model = load_model("gender_model_v2.keras")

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

male_ads = load_ads("ads/male-ads")
female_ads = load_ads("ads/female-ads")
default_ads = load_ads("ads/default-ads")

def get_random_ad(ad_list):
    return random.choice(ad_list) if len(ad_list) > 0 else None

current_ad = None
last_ad_change = 0
AD_INTERVAL = 5  # seconds

# =========================
# GENDER PREDICTION
# =========================
def predict_gender(face_img):
    # Convert OpenCV BGR to TensorFlow RGB
    face_rgb = cv2.cvtColor(face_img, cv2.COLOR_BGR2RGB)
    
    img = cv2.resize(face_rgb, (128, 128))
    img = img.astype("float32") / 255.0
    img = np.expand_dims(img, axis=0)

    pred = model.predict(img, verbose=0)[0][0]
    return "Male" if pred < 0.5 else "Female"

# =========================
# CAMERA + MEDIAPIPE DETECTOR
# =========================
cap = cv2.VideoCapture(0)

# Initialize MediaPipe Face Detection
mp_face_detection = mp.solutions.face_detection
face_detection = mp_face_detection.FaceDetection(model_selection=0, min_detection_confidence=0.6)

# =========================
# TIMERS
# =========================
prev_time = time.time()
last_prediction_time = 0
PRED_INTERVAL = 0.5

last_gender = "Unknown"
last_seen_time = time.time()
DEFAULT_TIMEOUT = 3

# =========================
# MAIN LOOP
# =========================
while True:
    ret, frame = cap.read()
    if not ret:
        break

    now = time.time()
    ih, iw, _ = frame.shape # Get frame dimensions

    # MediaPipe requires RGB images
    rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    
    # Process the frame to find faces
    results = face_detection.process(rgb_frame)

    faces_scaled = []
    
    # If faces are found, extract their bounding boxes
    if results.detections:
        for detection in results.detections:
            bboxC = detection.location_data.relative_bounding_box
            # Convert relative coordinates to absolute pixel coordinates
            x = int(bboxC.xmin * iw)
            y = int(bboxC.ymin * ih)
            w = int(bboxC.width * iw)
            h = int(bboxC.height * ih)
            faces_scaled.append((x, y, w, h))

    # =========================
    # IF FACE DETECTED
    # =========================
    if len(faces_scaled) > 0:
        last_seen_time = now

        # Get the biggest face only (closest to camera)
        x, y, w, h = max(faces_scaled, key=lambda f: f[2] * f[3])
        
        # Add padding so the model sees the whole head (hair, jawline)
        padding = 30
        y1 = max(0, y - padding)
        y2 = min(frame.shape[0], y + h + padding)
        x1 = max(0, x - padding)
        x2 = min(frame.shape[1], x + w + padding)
        
        face_img = frame[y1:y2, x1:x2]

        # Check to make sure the face image isn't empty
        if face_img.size > 0:
            # Predict every 0.5s
            if now - last_prediction_time > PRED_INTERVAL:
                last_gender = predict_gender(face_img)
                last_prediction_time = now

        gender = last_gender
        color = (0, 255, 0) if gender == "Male" else (255, 0, 255)

        # Draw face box 
        cv2.rectangle(frame, (x, y), (x+w, y+h), color, 2)
        cv2.putText(frame, gender, (x, y-10),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.9, color, 2)

        # Update ad based on gender
        if now - last_ad_change > AD_INTERVAL:
            if gender == "Male":
                current_ad = get_random_ad(male_ads)
            elif gender == "Female":
                current_ad = get_random_ad(female_ads)
            else:
                # This handles "Unknown" while a face is present
                current_ad = get_random_ad(default_ads) 
            last_ad_change = now

    # =========================
    # NO FACE DETECTED
    # =========================
    else:
        # Revert to default ads if no face is seen for DEFAULT_TIMEOUT
        if now - last_seen_time > DEFAULT_TIMEOUT:
            if now - last_ad_change > AD_INTERVAL:
                current_ad = get_random_ad(default_ads)
                last_ad_change = now

    # =========================
    # SHOW AD WINDOW
    # =========================
    if current_ad is not None:
        cv2.imshow("Ad Screen", current_ad)

    # =========================
    # FPS DISPLAY
    # =========================
    fps = 1 / (now - prev_time)
    prev_time = now

    cv2.putText(frame, f"FPS: {int(fps)}", (10, 30),
                cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 255), 2)

    # =========================
    # SHOW CAMERA
    # =========================
    cv2.imshow("Smart Ads System", frame)

    # Press 'q' to quit
    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

# =========================
# CLEAN EXIT
# =========================
cap.release()
cv2.destroyAllWindows()
face_detection.close()
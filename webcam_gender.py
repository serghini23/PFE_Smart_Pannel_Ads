import cv2
import numpy as np
import tensorflow as tf
import time

# ===== Load model =====
model = tf.keras.models.load_model("gender_model_v2.keras")

# ===== Load face detector =====
face_cascade = cv2.CascadeClassifier(
    cv2.data.haarcascades + "haarcascade_frontalface_default.xml"
)

# ===== Webcam =====
cap = cv2.VideoCapture(0)
cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)

img_size = 128

prev_time = time.time()

while True:
    ret, frame = cap.read()
    if not ret:
        break

    # ===== Resize for faster detection =====
    small_frame = cv2.resize(frame, (320, 240))
    gray = cv2.cvtColor(small_frame, cv2.COLOR_BGR2GRAY)

    faces = face_cascade.detectMultiScale(gray, 1.1, 5)

    # Scale coordinates back
    scale_x = frame.shape[1] / 320
    scale_y = frame.shape[0] / 240

    faces_scaled = [
        (int(x*scale_x), int(y*scale_y), int(w*scale_x), int(h*scale_y))
        for (x,y,w,h) in faces
    ]

    # ===== Prepare batch =====
    face_imgs = []
    coords = []

    for (x, y, w, h) in faces_scaled:
        face_img = frame[y:y+h, x:x+w]
        face_img = cv2.resize(face_img, (img_size, img_size))
        face_img = face_img.astype(np.float32) / 255.0

        face_imgs.append(face_img)
        coords.append((x, y, w, h))

    # ===== Batch prediction =====
    if face_imgs:
        face_imgs_np = np.array(face_imgs)
        preds = model.predict(face_imgs_np, verbose=0)

        for (x, y, w, h), pred in zip(coords, preds):
            label = "Female" if pred[0] > 0.5 else "Male"
            color = (0, 255, 0) if label == "Male" else (255, 0, 0)

            cv2.rectangle(frame, (x, y), (x+w, y+h), color, 2)
            cv2.putText(frame, label, (x, y-10),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.9, color, 2)

    # ===== FPS calculation =====
    curr_time = time.time()
    fps = 1 / (curr_time - prev_time)
    prev_time = curr_time

    cv2.putText(frame, f"FPS: {int(fps)}", (10, 30),
                cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 255), 2)

    # ===== Show =====
    cv2.imshow("Optimized Gender Detection", frame)

    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()
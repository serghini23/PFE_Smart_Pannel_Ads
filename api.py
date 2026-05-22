from flask import Flask, request, jsonify
from flask_cors import CORS
import tensorflow as tf
import numpy as np
import cv2

app = Flask(__name__, static_folder="static")
CORS(app)
model = tf.keras.models.load_model("gender_model_v2.keras")
img_size = 128

@app.route("/predict", methods=["POST"])
def predict():
    file = request.files["image"]

    file_bytes = np.frombuffer(file.read(), np.uint8)
    img = cv2.imdecode(file_bytes, cv2.IMREAD_COLOR)

    img = cv2.resize(img, (img_size, img_size))
    img = img.astype(np.float32) / 255.0
    img = np.expand_dims(img, axis=0)

    pred = model.predict(img)[0][0]
    gender = "Female" if pred > 0.5 else "Male"

    return jsonify({"gender": gender})

if __name__ == "__main__":
    app.run(debug=True)
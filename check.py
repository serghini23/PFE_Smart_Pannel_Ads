import numpy as np
import tensorflow as tf
from tensorflow.keras.preprocessing import image

# 1. Wake up your newly trained brain
print("Loading model...")
model = tf.keras.models.load_model("gender_model_v2.keras")

# 2. Pick an image to test (change this path!)
test_image_path = r"C:\Users\hp\Desktop\sergio-ramos-kyiv-july-spain-final-match-uefa-euro-spain-italy-kiev-ukraine-83561924.webp"

# 3. Prep the image exactly how the model likes it
img = image.load_img(test_image_path, target_size=(128, 128))
img_array = image.img_to_array(img) / 255.0
img_array = np.expand_dims(img_array, axis=0) # Adds the batch dimension

# 4. Make the prediction!
print("Predicting...")
prediction = model.predict(img_array)[0][0]

# 5. The Reveal
if prediction < 0.4:
    gender = f"Male ({100 - (prediction * 100):.1f}% confident)"
elif prediction > 0.6:
    gender = f"Female ({(prediction * 100):.1f}% confident)"
else:
    gender = f"Uncertain / Confused (Raw Score: {prediction:.4f})"
    
print(f"Result: {gender}")
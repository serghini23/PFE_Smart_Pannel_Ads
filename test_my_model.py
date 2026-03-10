import os
import cv2
import numpy as np
import tensorflow as tf
from sklearn.model_selection import train_test_split
from tensorflow.keras.applications import MobileNetV2
from tensorflow.keras.models import Model
from tensorflow.keras.layers import Dense, GlobalAveragePooling2D, Dropout
from tensorflow.keras.optimizers import Adam

# Paramètres
data_dir = r"C:\Users\hp\Downloads\dataset_pfe\UTKFace"
img_size = 128
batch_size = 32
max_samples = 15000

# Charger les chemins et labels
print("Loading image paths...")
filenames = [f for f in os.listdir(data_dir) if f.endswith(".jpg")][:max_samples]
X_paths, Y = [], []

# FIXED: Added indentation for the loop and try/except block
for f in filenames:
    try:
        gender = int(f.split("_")[1])
        X_paths.append(os.path.join(data_dir, f))
        Y.append(gender)
    except: 
        continue

X_train_p, X_temp_p, Y_train, Y_temp = train_test_split(X_paths, np.array(Y), test_size=0.2)
X_val_p, X_test_p, Y_val, Y_test = train_test_split(X_temp_p, Y_temp, test_size=0.5)

# FIXED: Added indentation for the function body and the if statement
def process_img(path, label, augment=False):
    img = tf.io.read_file(path)
    img = tf.image.decode_jpeg(img, channels=3)
    img = tf.image.resize(img, [img_size, img_size])
    if augment:
        img = tf.image.random_flip_left_right(img)
        img = tf.image.random_brightness(img, max_delta=0.2)
    return img / 255.0, label

train_ds = tf.data.Dataset.from_tensor_slices((X_train_p, Y_train)).shuffle(1000).map(lambda x, y: process_img(x, y, True)).batch(batch_size).prefetch(1)
val_ds = tf.data.Dataset.from_tensor_slices((X_val_p, Y_val)).map(process_img).batch(batch_size)

# Build Expert Model
print("Building the Expert Brain...")
base_model = MobileNetV2(weights='imagenet', include_top=False, input_shape=(img_size, img_size, 3))

# FIXED: Added indentation for the loop bodies
for layer in base_model.layers[:-20]:
    layer.trainable = False
for layer in base_model.layers[-20:]:
    layer.trainable = True

x = GlobalAveragePooling2D()(base_model.output)
x = Dense(128, activation='relu')(x)
x = Dropout(0.5)(x)
out = Dense(1, activation='sigmoid')(x)

model = Model(inputs=base_model.input, outputs=out)

# Compile
model.compile(optimizer=Adam(learning_rate=0.00001), loss='binary_crossentropy', metrics=['accuracy'])

# Train
print("Starting training...")
model.fit(train_ds, validation_data=val_ds, epochs=15)

# Save
model.save("gender_model_v2.keras")
print("Done! Saved as gender_model_v2.keras")
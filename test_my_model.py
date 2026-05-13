import os
import numpy as np
import tensorflow as tf
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from tensorflow.keras.applications import MobileNetV2
from tensorflow.keras.models import Model
from tensorflow.keras.layers import Dense, GlobalAveragePooling2D, Dropout
from tensorflow.keras.optimizers import Adam

# --- 1. CONFIGURATION ---
data_dir = r"C:\Users\hp\Downloads\dataset_pfe\UTKFace"
img_size = 128
batch_size = 32
max_samples = 15000  # Adjust based on your RAM

# --- 2. DATA LOADING ---
print("Scanning directory for images...")
filenames = [f for f in os.listdir(data_dir) if f.endswith(".jpg")][:max_samples]
X_paths, Y = [], []

for f in filenames:
    try:
        # UTKFace format: [age]_[gender]_[race]_[date].jpg
        # gender: 0 (male), 1 (female)
        parts = f.split("_")
        if len(parts) > 1:
            gender = int(parts[1])
            X_paths.append(os.path.join(data_dir, f))
            Y.append(gender)
    except (IndexError, ValueError):
        continue

# Split into Train (80%), Validation (10%), and Test (10%)
X_train_p, X_temp_p, Y_train, Y_temp = train_test_split(X_paths, np.array(Y), test_size=0.2, random_state=42)
X_val_p, X_test_p, Y_val, Y_test = train_test_split(X_temp_p, Y_temp, test_size=0.5, random_state=42)

# --- 3. ADVANCED PREPROCESSING & AUGMENTATION ---
def process_img(path, label, augment=False):
    # Read and decode
    img = tf.io.read_file(path)
    img = tf.image.decode_jpeg(img, channels=3)
    img = tf.image.resize(img, [img_size, img_size])
    
    if augment:
        # Horizontal Flip
        img = tf.image.random_flip_left_right(img)
        
        # Imperfect Lighting (Brightness & Contrast)
        img = tf.image.random_brightness(img, max_delta=0.3)
        img = tf.image.random_contrast(img, lower=0.7, upper=1.3)
        img = tf.image.random_saturation(img, lower=0.7, upper=1.3)
        
        # Simulating "Half-Face" / Zoomed views via Random Cropping
        # We crop between 80% and 100% of the original image
        crop_fraction = tf.random.uniform([], minval=0.8, maxval=1.0)
        new_size = tf.cast(img_size * crop_fraction, tf.int32)
        img = tf.image.random_crop(img, size=[new_size, new_size, 3])
        img = tf.image.resize(img, [img_size, img_size]) # Back to 128x128

    # Normalize to [0, 1]
    return img / 255.0, label

# Create TF Data Pipelines
train_ds = tf.data.Dataset.from_tensor_slices((X_train_p, Y_train))
train_ds = train_ds.shuffle(1000).map(lambda x, y: process_img(x, y, True), num_parallel_calls=tf.data.AUTOTUNE)
train_ds = train_ds.batch(batch_size).prefetch(tf.data.AUTOTUNE)

val_ds = tf.data.Dataset.from_tensor_slices((X_val_p, Y_val))
val_ds = val_ds.map(lambda x, y: process_img(x, y, False), num_parallel_calls=tf.data.AUTOTUNE)
val_ds = val_ds.batch(batch_size).prefetch(tf.data.AUTOTUNE)

# --- 4. MODEL ARCHITECTURE ---
print("Building fine-tuned MobileNetV2...")
base_model = MobileNetV2(weights='imagenet', include_top=False, input_shape=(img_size, img_size, 3))

# Fine-tuning Strategy: Freeze most layers, unfreeze the very end
base_model.trainable = True
for layer in base_model.layers[:-20]:
    layer.trainable = False

x = GlobalAveragePooling2D()(base_model.output)
x = Dense(128, activation='relu')(x)
x = Dropout(0.5)(x)
output = Dense(1, activation='sigmoid')(x)

model = Model(inputs=base_model.input, outputs=output)

model.compile(
    optimizer=Adam(learning_rate=0.00005),
    loss='binary_crossentropy',
    metrics=['accuracy']
)

# --- 5. TRAINING ---
print("Starting training phase...")
history = model.fit(
    train_ds,
    validation_data=val_ds,
    epochs=15
)

# Save the expert model
model.save("gender_model_final.keras")
print("Model saved successfully!")

# --- 6. VISUALIZATION ---
def plot_results(history):
    acc = history.history['accuracy']
    val_acc = history.history['val_accuracy']
    loss = history.history['loss']
    val_loss = history.history['val_loss']
    epochs_range = range(len(acc))

    plt.figure(figsize=(14, 5))

    # Plot Accuracy
    plt.subplot(1, 2, 1)
    plt.plot(epochs_range, acc, label='Training Accuracy', color='#2ca02c', lw=2)
    plt.plot(epochs_range, val_acc, label='Validation Accuracy', color='#d62728', lw=2)
    plt.title('Model Accuracy')
    plt.xlabel('Epochs')
    plt.ylabel('Percentage')
    plt.legend()
    plt.grid(alpha=0.3)

    # Plot Loss
    plt.subplot(1, 2, 2)
    plt.plot(epochs_range, loss, label='Training Loss', color='#1f77b4', lw=2)
    plt.plot(epochs_range, val_loss, label='Validation Loss', color='#ff7f0e', lw=2)
    plt.title('Model Loss (Binary Crossentropy)')
    plt.xlabel('Epochs')
    plt.ylabel('Loss Value')
    plt.legend()
    plt.grid(alpha=0.3)

    plt.tight_layout()
    plt.show()

plot_results(history)
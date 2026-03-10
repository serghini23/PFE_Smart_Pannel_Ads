# ---------------------------------
# Dataset : UTKFace
# Version: Avec ImageDataGenerator pour économiser la mémoire
# ---------------------------------

import os
import cv2
import numpy as np
from sklearn.model_selection import train_test_split
import tensorflow as tf
from tensorflow.keras.applications import MobileNetV2
from tensorflow.keras.models import Model
from tensorflow.keras.layers import Dense, GlobalAveragePooling2D
from tensorflow.keras.optimizers import Adam
from tensorflow.keras.preprocessing.image import ImageDataGenerator
import matplotlib.pyplot as plt

# Paramètres
data_dir = r"C:\Users\hp\Downloads\dataset_pfe\UTKFace"
img_size = 128
batch_size = 32
max_samples = 10000  # Utilise jusqu'à 10,000 images

# ===== Étape 1 : Charger les chemins et labels =====
print("Collecte des chemins d'images...")
filenames = [f for f in os.listdir(data_dir) if f.endswith(".jpg")][:max_samples]
print(f"Total: {len(filenames)} images trouvées")

X_paths = []
Y = []

for filename in filenames:
    try:
        gender = int(filename.split("_")[1])
        X_paths.append(os.path.join(data_dir, filename))
        Y.append(gender)
    except:
        continue

Y = np.array(Y)

# Séparer les images
X_train_paths, X_temp_paths, Y_train, Y_temp = train_test_split(
    X_paths, Y, test_size=0.3, random_state=42
)
X_val_paths, X_test_paths, Y_val, Y_test = train_test_split(
    X_temp_paths, Y_temp, test_size=0.5, random_state=42
)

print(f"Train: {len(X_train_paths)}, Val: {len(X_val_paths)}, Test: {len(X_test_paths)}")

# ===== Étape 2 : Créer les générateurs =====
def load_image(img_path, label):
    """Charge une image et la prépare"""
    img = cv2.imread(img_path.numpy().decode())
    if img is None:
        img = np.zeros((img_size, img_size, 3), dtype=np.uint8)
    img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    img = cv2.resize(img, (img_size, img_size))
    img = img.astype(np.float32) / 255.0
    return img, label

# Créer les datasets TensorFlow
def create_dataset(image_paths, labels, batch_size, shuffle=True):
    dataset = tf.data.Dataset.from_tensor_slices((image_paths, labels))
    if shuffle:
        dataset = dataset.shuffle(buffer_size=len(image_paths))
    dataset = dataset.map(
        lambda x, y: tf.py_function(load_image, [x, y], [tf.float32, tf.int32]),
        num_parallel_calls=tf.data.AUTOTUNE
    )
    # Définir les formes
    dataset = dataset.map(lambda x, y: (tf.reshape(x, [img_size, img_size, 3]), 
                                        tf.reshape(y, [])))
    dataset = dataset.batch(batch_size).prefetch(tf.data.AUTOTUNE)
    return dataset

train_dataset = create_dataset(X_train_paths, Y_train, batch_size)
val_dataset = create_dataset(X_val_paths, Y_val, batch_size, shuffle=False)
test_dataset = create_dataset(X_test_paths, Y_test, batch_size, shuffle=False)

# ===== Étape 3 : Construire le modèle =====
print("\nConstruction du modèle...")
base_model = MobileNetV2(weights='imagenet', include_top=False, 
                         input_shape=(img_size, img_size, 3))
x = base_model.output
x = GlobalAveragePooling2D()(x)
x = Dense(128, activation='relu')(x)
predictions = Dense(1, activation='sigmoid')(x)

model = Model(inputs=base_model.input, outputs=predictions)

# Geler les couches de base
for layer in base_model.layers:
    layer.trainable = False

# ===== Étape 4 : Compiler =====
model.compile(optimizer=Adam(learning_rate=0.0001), 
              loss='binary_crossentropy', metrics=['accuracy'])

# ===== Étape 5 : Entraîner =====
print("\nEntraînement du modèle...")
history = model.fit(
    train_dataset,
    validation_data=val_dataset,
    epochs=10,
    verbose=1
)

# ===== Étape 6 : Évaluer =====
print("\nÉvaluation sur test set...")
loss, acc = model.evaluate(test_dataset)
print(f"Précision sur test set: {acc:.4f}")

# Visualiser la courbe d'entraînement
plt.figure(figsize=(10, 5))
plt.plot(history.history['accuracy'], label='train accuracy')
plt.plot(history.history['val_accuracy'], label='val accuracy')
plt.xlabel('Epoch')
plt.ylabel('Accuracy')
plt.legend()
plt.grid()
plt.savefig('training_curve.png')
print("Courbe sauvegardée: training_curve.png")
plt.show()

# ===== Étape 7 : Sauvegarder =====
model.save("gender_model.h5")
print("Modèle sauvegardé: gender_model.h5")

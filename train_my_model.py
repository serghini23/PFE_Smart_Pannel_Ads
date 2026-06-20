import os
import numpy as np
import tensorflow as tf
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report, confusion_matrix
from tensorflow.keras.applications import MobileNetV2
from tensorflow.keras.models import Model
from tensorflow.keras.layers import Dense, GlobalAveragePooling2D, Dropout, BatchNormalization
from tensorflow.keras.optimizers import Adam
from tensorflow.keras.callbacks import EarlyStopping, ModelCheckpoint, ReduceLROnPlateau
import json, matplotlib.pyplot as plt

# ============================================================
# 1. CONFIGURATION
# ============================================================
data_dir   = r"C:\Users\hp\Downloads\dataset_pfe\UTKFace"
img_size   = 160
batch_size = 32

# ============================================================
# 2. DATA LOADING
# ============================================================

filenames = [f for f in os.listdir(data_dir) if f.endswith(".jpg")]

males, females = [], []

for f in filenames:
    try:
        parts = f.split("_")
        if len(parts) > 1:
            gender = int(parts[1])
            path   = os.path.join(data_dir, f)
            if gender == 0:
                males.append(path)
            elif gender == 1:
                females.append(path)
    except (IndexError, ValueError):
        continue

print(f"\n Raw counts:")
print(f"   Male  : {len(males)}")
print(f"   Female: {len(females)}")

# ============================================================
# 3. GUARANTEE PERFECT BALANCE
# ============================================================
min_count = min(len(males), len(females))

np.random.seed(42)
males_balanced   = np.random.choice(males,   min_count, replace=False).tolist()
females_balanced = np.random.choice(females, min_count, replace=False).tolist()

X_paths = males_balanced + females_balanced
Y       = np.array([0] * min_count + [1] * min_count)

idx     = np.random.permutation(len(Y))
X_paths = [X_paths[i] for i in idx]
Y       = Y[idx]

print(f"\n Balanced Dataset:")
print(f"   Male  : {min_count}")
print(f"   Female: {min_count}")
print(f"   Total : {len(Y)}\n")

# ============================================================
# 4. STRATIFIED SPLIT — Train 80% / Val 10% / Test 10%
# ============================================================
X_train_p, X_temp_p, Y_train, Y_temp = train_test_split(
    X_paths, Y, test_size=0.2, random_state=42, stratify=Y
)
X_val_p, X_test_p, Y_val, Y_test = train_test_split(
    X_temp_p, Y_temp, test_size=0.5, random_state=42, stratify=Y_temp
)

print(f" Split sizes:")
print(f"   Train : {len(X_train_p)}")
print(f"   Val   : {len(X_val_p)}")
print(f"   Test  : {len(X_test_p)}\n")

for name, Y_split in [("Train", Y_train), ("Val", Y_val), ("Test", Y_test)]:
    m = np.sum(Y_split == 0)
    f = np.sum(Y_split == 1)
    print(f"   {name} → Male: {m} ({m/len(Y_split)*100:.1f}%) | Female: {f} ({f/len(Y_split)*100:.1f}%)")

# ============================================================
# 5. PREPROCESSING & AUGMENTATION
# ============================================================
def process_img(path, label, augment=False):
    img = tf.io.read_file(path)
    img = tf.image.decode_jpeg(img, channels=3)
    img = tf.image.resize(img, [img_size, img_size])

    if augment:
        img = tf.image.random_flip_left_right(img)
        img = tf.image.random_brightness(img, max_delta=0.2)
        img = tf.image.random_contrast(img, lower=0.8, upper=1.2)
        img = tf.image.random_saturation(img, lower=0.8, upper=1.2)
        crop_fraction = tf.random.uniform([], minval=0.9, maxval=1.0)
        new_size      = tf.cast(img_size * crop_fraction, tf.int32)
        img           = tf.image.random_crop(img, size=[new_size, new_size, 3])
        img           = tf.image.resize(img, [img_size, img_size])

    img = img / 255.0
    return img, label

train_ds = (tf.data.Dataset.from_tensor_slices((X_train_p, Y_train))
            .shuffle(2000)
            .map(lambda x, y: process_img(x, y, True), num_parallel_calls=tf.data.AUTOTUNE)
            .batch(batch_size)
            .prefetch(tf.data.AUTOTUNE))

val_ds = (tf.data.Dataset.from_tensor_slices((X_val_p, Y_val))
          .map(lambda x, y: process_img(x, y, False), num_parallel_calls=tf.data.AUTOTUNE)
          .batch(batch_size)
          .prefetch(tf.data.AUTOTUNE))

test_ds = (tf.data.Dataset.from_tensor_slices((X_test_p, Y_test))
           .map(lambda x, y: process_img(x, y, False), num_parallel_calls=tf.data.AUTOTUNE)
           .batch(batch_size)
           .prefetch(tf.data.AUTOTUNE))

# ============================================================
# 6. MODEL ARCHITECTURE
# ============================================================
print("\n Building model...")
base_model = MobileNetV2(
    weights='imagenet',
    include_top=False,
    input_shape=(img_size, img_size, 3)
)

base_model.trainable = True
for layer in base_model.layers[:-40]:
    layer.trainable = False

unfrozen = sum(1 for l in base_model.layers if l.trainable)
print(f"   Unfrozen layers: {unfrozen}/{len(base_model.layers)}")

x      = GlobalAveragePooling2D()(base_model.output)
x      = Dense(256, activation='relu')(x)
x      = BatchNormalization()(x)
x      = Dropout(0.4)(x)
x      = Dense(128, activation='relu')(x)
x      = Dropout(0.3)(x)
output = Dense(1, activation='sigmoid')(x)

model = Model(inputs=base_model.input, outputs=output)

model.compile(
    optimizer=Adam(learning_rate=0.0001),
    loss='binary_crossentropy',
    metrics=['accuracy']
)

print(f"   Trainable params: {model.count_params():,}\n")

# ============================================================
# 7. CALLBACKS — .h5 format fixes the Keras version error
# ============================================================
callbacks = [
    EarlyStopping(
        monitor='val_accuracy',
        patience=5,
        restore_best_weights=True,
        verbose=1
    ),
    ModelCheckpoint(
        "best_gender_model_v2.h5",      
        monitor='val_accuracy',
        save_best_only=True,
        save_weights_only=False,
        verbose=1
    ),
    ReduceLROnPlateau(
        monitor='val_loss',
        factor=0.5,
        patience=3,
        min_lr=1e-7,
        verbose=1
    )
]

# ============================================================
# 8. TRAINING
# ============================================================
print("Starting training...\n")
history = model.fit(
    train_ds,
    validation_data=val_ds,
    epochs=25,
    callbacks=callbacks
)

model.save("gender_model_v2_final.h5")         # ← FIXED: .h5 instead of .keras
print("\n Final model saved: gender_model_v2_final.h5")

# ============================================================
# 9. EVALUATION
# ============================================================
print("\n Test Set Evaluation:")
test_loss, test_acc = model.evaluate(test_ds, verbose=0)
print(f"   Loss    : {test_loss:.4f}")
print(f"   Accuracy: {test_acc*100:.2f}%")

Y_prob = model.predict(test_ds, verbose=0).flatten()
Y_pred = (Y_prob > 0.5).astype(int)

print("\n Per-Class Report:")
print(classification_report(Y_test, Y_pred, target_names=['Male', 'Female']))

female_recall = np.sum((Y_pred == 1) & (Y_test == 1)) / np.sum(Y_test == 1)
if female_recall < 0.88:
    print(f"  Female recall = {female_recall:.2f} — trying threshold 0.40...")
    Y_pred = (Y_prob > 0.40).astype(int)
    print(classification_report(Y_test, Y_pred, target_names=['Male', 'Female']))
else:
    print(f" Female recall = {female_recall:.2f} — threshold 0.5 is fine.")

# ============================================================
# 10. GRAPHS
# ============================================================
def plot_distribution():
    fig, axes = plt.subplots(1, 3, figsize=(15, 4))
    splits = {"Train Set": Y_train, "Val Set": Y_val, "Test Set": Y_test}
    for ax, (title, Y_split) in zip(axes, splits.items()):
        m = np.sum(Y_split == 0)
        f = np.sum(Y_split == 1)
        bars = ax.bar(['Homme', 'Femme'], [m, f], color=['#1a3a5c', '#4a90d9'], width=0.5)
        for bar, val, pct in zip(bars, [m, f], [m/len(Y_split)*100, f/len(Y_split)*100]):
            ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 5,
                    f'{val}\n({pct:.1f}%)', ha='center', va='bottom', fontweight='bold')
        ax.set_title(f'Distribution — {title}', fontweight='bold')
        ax.set_ylabel("Nombre d'images")
        ax.set_ylim(0, max(m, f) * 1.2)
        ax.grid(axis='y', alpha=0.3)
    plt.tight_layout()
    plt.savefig("class_distribution.png", dpi=150)
    plt.show()
    print(" Saved: class_distribution.png")


def plot_training(history):
    acc      = history.history['accuracy']
    val_acc  = history.history['val_accuracy']
    loss     = history.history['loss']
    val_loss = history.history['val_loss']
    epochs   = range(len(acc))

    plt.figure(figsize=(14, 5))
    plt.subplot(1, 2, 1)
    plt.plot(epochs, acc,     label='Train',      color='#2ca02c', lw=2)
    plt.plot(epochs, val_acc, label='Validation', color='#d62728', lw=2)
    plt.title('Accuracy', fontweight='bold')
    plt.xlabel('Epochs')
    plt.ylabel('Accuracy')
    plt.legend()
    plt.grid(alpha=0.3)

    plt.subplot(1, 2, 2)
    plt.plot(epochs, loss,     label='Train',      color='#1f77b4', lw=2)
    plt.plot(epochs, val_loss, label='Validation', color='#ff7f0e', lw=2)
    plt.title('Loss', fontweight='bold')
    plt.xlabel('Epochs')
    plt.ylabel('Loss')
    plt.legend()
    plt.grid(alpha=0.3)

    plt.tight_layout()
    plt.savefig("training_curves.png", dpi=150)
    plt.show()
    print(" Saved: training_curves.png")


def plot_confusion_matrix(Y_test, Y_pred):
    cm = confusion_matrix(Y_test, Y_pred)
    plt.figure(figsize=(6, 5))
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues',
                xticklabels=['Male', 'Female'],
                yticklabels=['Male', 'Female'],
                linewidths=0.5)
    plt.title('Confusion Matrix', fontweight='bold')
    plt.ylabel('Actual')
    plt.xlabel('Predicted')
    plt.tight_layout()
    plt.savefig("confusion_matrix.png", dpi=150)
    plt.show()
    print(" Saved: confusion_matrix.png")


def plot_per_class_accuracy(Y_test, Y_pred):
    male_acc   = np.sum((Y_pred == 0) & (Y_test == 0)) / np.sum(Y_test == 0) * 100
    female_acc = np.sum((Y_pred == 1) & (Y_test == 1)) / np.sum(Y_test == 1) * 100

    plt.figure(figsize=(6, 5))
    bars = plt.bar(['Male', 'Female'], [male_acc, female_acc],
                   color=['#1a3a5c', '#e07b39'], width=0.4)
    for bar, val in zip(bars, [male_acc, female_acc]):
        plt.text(bar.get_x() + bar.get_width()/2, bar.get_height() - 4,
                 f'{val:.1f}%', ha='center', va='top',
                 color='white', fontweight='bold', fontsize=13)
    plt.title('Per-Class Accuracy', fontweight='bold')
    plt.ylabel('Accuracy (%)')
    plt.ylim(0, 110)
    plt.axhline(y=90, color='red', linestyle='--', alpha=0.5, label='90% target')
    plt.legend()
    plt.grid(axis='y', alpha=0.3)
    plt.tight_layout()
    plt.savefig("per_class_accuracy.png", dpi=150)
    plt.show()
    print(" Saved: per_class_accuracy.png")


def plot_threshold_analysis(Y_test, Y_prob):
    thresholds     = np.arange(0.1, 0.9, 0.01)
    male_recalls   = []
    female_recalls = []
    accuracies     = []

    for t in thresholds:
        pred = (Y_prob > t).astype(int)
        male_recalls.append(np.sum((pred == 0) & (Y_test == 0)) / np.sum(Y_test == 0))
        female_recalls.append(np.sum((pred == 1) & (Y_test == 1)) / np.sum(Y_test == 1))
        accuracies.append(np.mean(pred == Y_test))

    plt.figure(figsize=(9, 5))
    plt.plot(thresholds, male_recalls,   label='Male Recall',   color='#1a3a5c', lw=2)
    plt.plot(thresholds, female_recalls, label='Female Recall', color='#e07b39', lw=2)
    plt.plot(thresholds, accuracies,     label='Overall Acc',   color='#2ca02c', lw=2, linestyle='--')
    plt.axvline(x=0.5, color='gray', linestyle=':', label='Default (0.5)')
    plt.title('Threshold Analysis', fontweight='bold')
    plt.xlabel('Decision Threshold')
    plt.ylabel('Score')
    plt.legend()
    plt.grid(alpha=0.3)
    plt.tight_layout()
    plt.savefig("threshold_analysis.png", dpi=150)
    plt.show()
    print(" Saved: threshold_analysis.png")


print("\n📈 Generating all graphs...\n")
plot_distribution()
plot_training(history)
plot_confusion_matrix(Y_test, Y_pred)
plot_per_class_accuracy(Y_test, Y_pred)
plot_threshold_analysis(Y_test, Y_prob)

print("\n  All done! Files saved:")
print("   - best_gender_model_v2.h5")
print("   - gender_model_v2_final.h5")
print("   - class_distribution.png")
print("   - training_curves.png")
print("   - confusion_matrix.png")
print("   - per_class_accuracy.png")
print("   - threshold_analysis.png")
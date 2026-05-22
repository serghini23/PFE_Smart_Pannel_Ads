import cv2
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from matplotlib.gridspec import GridSpec
import mediapipe as mp
from tensorflow.keras.models import load_model
from collections import deque
import time, os, random

# ─── CONFIGURATION ────────────────────────────────────────────────────────────
MODEL_PATH   = "best_gender_model_v2.h5"   # ← ton modèle
VIDEO_SOURCE = 0                            # ← 0 = webcam, ou chemin vers une vidéo
N_FRAMES     = 200                          # nombre de frames à analyser
OUTPUT_DIR   = "rapport_images_opencv"
os.makedirs(OUTPUT_DIR, exist_ok=True)

# ─── COULEURS ─────────────────────────────────────────────────────────────────
NAVY  = "#1B3A6B"
BLUE  = "#2E75B6"
LBLUE = "#D6E4F0"
GRAY  = "#F2F5F8"
GREEN = "#2ecc71"
PINK  = "#e84393"

# ─── CHARGEMENT DU MODÈLE ─────────────────────────────────────────────────────
print("Chargement du modèle...")
model = load_model(MODEL_PATH)
print("Modèle chargé ✔")

# ─── MEDIAPIPE ────────────────────────────────────────────────────────────────
mp_face_detection = mp.solutions.face_detection
face_detection = mp_face_detection.FaceDetection(
    model_selection=0, min_detection_confidence=0.6
)

# ─── SMOOTHING (même logique que ton app) ─────────────────────────────────────
SMOOTH_WINDOW = 10
MAX_FACES = 5
prediction_buffers = [deque(maxlen=SMOOTH_WINDOW) for _ in range(MAX_FACES)]

def smooth_prediction(face_index, raw_score):
    buf = prediction_buffers[face_index]
    buf.append(raw_score)
    if len(buf) == 0:
        return "Unknown", 0.0
    avg_score  = np.mean(buf)
    label      = "Female" if avg_score >= 0.5 else "Male"
    confidence = abs(avg_score - 0.5) * 2
    return label, confidence

def predict_gender_raw(face_img):
    face_rgb = cv2.cvtColor(face_img, cv2.COLOR_BGR2RGB)
    img = cv2.resize(face_rgb, (200, 200))
    margin = 20
    img = img[margin:200-margin, margin:200-margin]
    img = cv2.resize(img, (160, 160))
    img = img.astype("float32") / 255.0
    img = np.expand_dims(img, axis=0)
    score = model.predict(img, verbose=0)[0][0]
    return float(score)

# ─── COLLECTE DES DONNÉES ─────────────────────────────────────────────────────
print(f"\nAnalyse de {N_FRAMES} frames depuis la source vidéo...")
cap = cv2.VideoCapture(VIDEO_SOURCE)

# Métriques collectées
raw_scores_all      = []      # scores bruts sigmoid
smoothed_scores_all = []      # scores lissés
labels_per_frame    = []      # "Male" / "Female" / "No face"
face_counts         = []      # nb de visages par frame
confidence_values   = []      # confiance par prédiction
fps_values          = []      # FPS réel
inference_times     = []      # temps d'inférence par face (ms)
ad_categories       = []      # catégorie pub déclenchée

frame_idx    = 0
last_seen    = time.time()
prev_time    = time.time()
last_fc      = 0

while frame_idx < N_FRAMES:
    ret, frame = cap.read()
    if not ret:
        # Si webcam ou vidéo courte, on rewind
        cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
        ret, frame = cap.read()
        if not ret:
            break

    now   = time.time()
    fps   = 1 / (now - prev_time + 1e-9)
    prev_time = now
    fps_values.append(fps)

    ih, iw, _ = frame.shape
    rgb_frame  = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    results    = face_detection.process(rgb_frame)

    faces = []
    if results.detections:
        for det in results.detections:
            bb = det.location_data.relative_bounding_box
            x  = int(bb.xmin * iw)
            y  = int(bb.ymin * ih)
            w  = int(bb.width  * iw)
            h  = int(bb.height * ih)
            faces.append((x, y, w, h))

    face_counts.append(len(faces))

    if faces:
        last_seen = now
        if len(faces) != last_fc:
            for b in prediction_buffers:
                b.clear()
        last_fc = len(faces)

        frame_labels = []
        for i, (x, y, w, h) in enumerate(faces[:MAX_FACES]):
            y1 = max(0, y - 40);  y2 = min(ih, y + h + 80)
            x1 = max(0, x - 40);  x2 = min(iw, x + w + 40)
            face_img = frame[y1:y2, x1:x2]
            if face_img.size == 0:
                continue

            t0        = time.time()
            raw       = predict_gender_raw(face_img)
            inf_ms    = (time.time() - t0) * 1000
            inference_times.append(inf_ms)

            label, conf = smooth_prediction(i, raw)
            raw_scores_all.append(raw)
            smoothed_scores_all.append(np.mean(prediction_buffers[i]))
            confidence_values.append(conf)
            frame_labels.append(label)

        males   = frame_labels.count("Male")
        females = frame_labels.count("Female")
        if males > females:      cat = "male"
        elif females > males:    cat = "female"
        elif males == females > 0: cat = "mixed"
        else:                    cat = "default"

        labels_per_frame.append(frame_labels[0] if frame_labels else "No face")
        ad_categories.append(cat)
    else:
        last_fc = 0
        labels_per_frame.append("No face")
        ad_categories.append("default")

    frame_idx += 1
    if frame_idx % 20 == 0:
        print(f"  Frame {frame_idx}/{N_FRAMES} ✔")

cap.release()
face_detection.close()
print(f"\nCollecte terminée — {len(raw_scores_all)} prédictions enregistrées\n")

# ══════════════════════════════════════════════════════════════════════════════
# GRAPHE 1 — Score brut vs Score lissé dans le temps
# ══════════════════════════════════════════════════════════════════════════════
if raw_scores_all:
    fig, ax = plt.subplots(figsize=(12, 4.5))
    fig.patch.set_facecolor("white")
    ax.set_facecolor(GRAY)
    ax.grid(color="white", linewidth=1.2, zorder=0)

    x_pred = np.arange(len(raw_scores_all))
    ax.plot(x_pred, raw_scores_all,      color=BLUE,  alpha=0.4, linewidth=1,   label="Score brut (sigmoid)")
    ax.plot(x_pred, smoothed_scores_all, color=NAVY,  linewidth=2.2, label="Score lissé (moyenne mobile)")
    ax.axhline(0.5, color="red", linestyle="--", linewidth=1.2, alpha=0.7, label="Seuil 0.5 (Male/Female)")
    ax.fill_between(x_pred, 0.5, smoothed_scores_all,
                    where=np.array(smoothed_scores_all) >= 0.5,
                    alpha=0.12, color=PINK, label="Zone Female")
    ax.fill_between(x_pred, smoothed_scores_all, 0.5,
                    where=np.array(smoothed_scores_all) < 0.5,
                    alpha=0.12, color=GREEN, label="Zone Male")

    ax.set_title("Évolution du Score de Prédiction — Brut vs Lissé", fontsize=13, fontweight="bold", color=NAVY)
    ax.set_xlabel("Numéro de prédiction", color=BLUE)
    ax.set_ylabel("Score sigmoid (0=Male, 1=Female)", color=BLUE)
    ax.set_ylim(0, 1)
    ax.tick_params(colors=NAVY)
    for sp in ax.spines.values(): sp.set_edgecolor(LBLUE)
    leg = ax.legend(framealpha=0.9, edgecolor=LBLUE)
    for t in leg.get_texts(): t.set_color(NAVY)

    plt.tight_layout()
    plt.savefig(f"{OUTPUT_DIR}/score_brut_vs_lisse.png", dpi=150, bbox_inches="tight")
    plt.close()
    print("score_brut_vs_lisse.png ✔")

# ══════════════════════════════════════════════════════════════════════════════
# GRAPHE 2 — Distribution de la confiance
# ══════════════════════════════════════════════════════════════════════════════
if confidence_values:
    fig, ax = plt.subplots(figsize=(8, 4.5))
    fig.patch.set_facecolor("white")
    ax.set_facecolor(GRAY)
    ax.grid(axis="y", color="white", linewidth=1.2, zorder=0)

    n, bins, patches = ax.hist(confidence_values, bins=20, color=BLUE,
                                edgecolor="white", linewidth=0.8, zorder=3)
    # Colorier les barres selon le niveau de confiance
    for patch, left in zip(patches, bins[:-1]):
        if left < 0.4:   patch.set_facecolor("#e74c3c")   # rouge = incertain
        elif left < 0.7: patch.set_facecolor(BLUE)        # bleu = moyen
        else:            patch.set_facecolor(NAVY)        # navy = confiant

    ax.axvline(np.mean(confidence_values), color="red", linestyle="--",
               linewidth=1.5, label=f"Moyenne : {np.mean(confidence_values):.2f}")
    ax.set_title("Distribution de la Confiance des Prédictions", fontsize=13, fontweight="bold", color=NAVY)
    ax.set_xlabel("Niveau de confiance (0 = incertain, 1 = certain)", color=BLUE)
    ax.set_ylabel("Nombre de prédictions", color=BLUE)
    ax.tick_params(colors=NAVY)
    for sp in ax.spines.values(): sp.set_edgecolor(LBLUE)

    patches_legend = [
        mpatches.Patch(color="#e74c3c", label="Faible (< 0.4)"),
        mpatches.Patch(color=BLUE,      label="Moyen (0.4–0.7)"),
        mpatches.Patch(color=NAVY,      label="Élevé (> 0.7)"),
    ]
    leg = ax.legend(handles=patches_legend, framealpha=0.9, edgecolor=LBLUE)
    for t in leg.get_texts(): t.set_color(NAVY)

    plt.tight_layout()
    plt.savefig(f"{OUTPUT_DIR}/distribution_confiance.png", dpi=150, bbox_inches="tight")
    plt.close()
    print("distribution_confiance.png ✔")

# ══════════════════════════════════════════════════════════════════════════════
# GRAPHE 3 — Répartition des labels par frame (timeline)
# ══════════════════════════════════════════════════════════════════════════════
fig, ax = plt.subplots(figsize=(12, 3))
fig.patch.set_facecolor("white")
ax.set_facecolor(GRAY)

color_map = {"Male": GREEN, "Female": PINK, "No face": "#95a5a6"}
for i, label in enumerate(labels_per_frame):
    ax.bar(i, 1, color=color_map.get(label, "gray"), width=1.0, edgecolor="none")

ax.set_title("Label Prédit par Frame — Timeline Complète", fontsize=13, fontweight="bold", color=NAVY)
ax.set_xlabel("Numéro de frame", color=BLUE)
ax.set_yticks([])
ax.tick_params(colors=NAVY)
for sp in ax.spines.values(): sp.set_edgecolor(LBLUE)

legend_patches = [
    mpatches.Patch(color=GREEN,     label="Male"),
    mpatches.Patch(color=PINK,      label="Female"),
    mpatches.Patch(color="#95a5a6", label="No face"),
]
leg = ax.legend(handles=legend_patches, loc="upper right", framealpha=0.9, edgecolor=LBLUE)
for t in leg.get_texts(): t.set_color(NAVY)

plt.tight_layout()
plt.savefig(f"{OUTPUT_DIR}/timeline_labels.png", dpi=150, bbox_inches="tight")
plt.close()
print("timeline_labels.png ✔")

# ══════════════════════════════════════════════════════════════════════════════
# GRAPHE 4 — Répartition des catégories publicitaires déclenchées
# ══════════════════════════════════════════════════════════════════════════════
from collections import Counter
cat_counts = Counter(ad_categories)
cats   = list(cat_counts.keys())
counts = list(cat_counts.values())
colors_pie = [GREEN, PINK, BLUE, "#95a5a6"][:len(cats)]

fig, ax = plt.subplots(figsize=(6, 5))
fig.patch.set_facecolor("white")

wedges, texts, autotexts = ax.pie(
    counts, labels=[c.upper() for c in cats],
    autopct="%1.1f%%", colors=colors_pie,
    startangle=140, pctdistance=0.75,
    wedgeprops={"edgecolor": "white", "linewidth": 2}
)
for t in texts:      t.set_color(NAVY);  t.set_fontsize(11)
for at in autotexts: at.set_color("white"); at.set_fontweight("bold"); at.set_fontsize(10)

ax.set_title("Répartition des Catégories Publicitaires Déclenchées",
             fontsize=12, fontweight="bold", color=NAVY, pad=16)
plt.tight_layout()
plt.savefig(f"{OUTPUT_DIR}/repartition_categories_pub.png", dpi=150, bbox_inches="tight")
plt.close()
print("repartition_categories_pub.png ✔")

# ══════════════════════════════════════════════════════════════════════════════
# GRAPHE 5 — FPS et temps d'inférence
# ══════════════════════════════════════════════════════════════════════════════
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 4))
fig.patch.set_facecolor("white")

for ax in (ax1, ax2):
    ax.set_facecolor(GRAY)
    ax.grid(color="white", linewidth=1.2, zorder=0)
    ax.tick_params(colors=NAVY)
    for sp in ax.spines.values(): sp.set_edgecolor(LBLUE)

# FPS
ax1.plot(fps_values, color=NAVY, linewidth=1.5, zorder=3)
ax1.axhline(np.mean(fps_values), color=BLUE, linestyle="--", linewidth=1.5,
            label=f"Moyenne : {np.mean(fps_values):.1f} FPS")
ax1.fill_between(range(len(fps_values)), fps_values, alpha=0.15, color=BLUE)
ax1.set_title("FPS en Temps Réel", fontsize=12, fontweight="bold", color=NAVY)
ax1.set_xlabel("Frame", color=BLUE);  ax1.set_ylabel("FPS", color=BLUE)
leg = ax1.legend(framealpha=0.9, edgecolor=LBLUE)
for t in leg.get_texts(): t.set_color(NAVY)

# Inference time
if inference_times:
    ax2.plot(inference_times, color=BLUE, linewidth=1.5, alpha=0.7, zorder=3)
    ax2.axhline(np.mean(inference_times), color=NAVY, linestyle="--", linewidth=1.5,
                label=f"Moyenne : {np.mean(inference_times):.1f} ms")
    ax2.fill_between(range(len(inference_times)), inference_times, alpha=0.15, color=BLUE)
    ax2.set_title("Temps d'Inférence par Visage", fontsize=12, fontweight="bold", color=NAVY)
    ax2.set_xlabel("Prédiction", color=BLUE);  ax2.set_ylabel("Temps (ms)", color=BLUE)
    leg = ax2.legend(framealpha=0.9, edgecolor=LBLUE)
    for t in leg.get_texts(): t.set_color(NAVY)

fig.suptitle("Performances Système — FPS & Inférence", fontsize=13,
             fontweight="bold", color=NAVY, y=1.01)
plt.tight_layout()
plt.savefig(f"{OUTPUT_DIR}/performances_systeme.png", dpi=150, bbox_inches="tight")
plt.close()
print("performances_systeme.png ✔")

# ══════════════════════════════════════════════════════════════════════════════
# GRAPHE 6 — Distribution du nombre de visages détectés par frame
# ══════════════════════════════════════════════════════════════════════════════
fc_counts = Counter(face_counts)
fig, ax = plt.subplots(figsize=(6, 4))
fig.patch.set_facecolor("white")
ax.set_facecolor(GRAY)
ax.grid(axis="y", color="white", linewidth=1.2, zorder=0)

xs = sorted(fc_counts.keys())
ys = [fc_counts[x] for x in xs]
bars = ax.bar([str(x) for x in xs], ys, color=BLUE, edgecolor="white", zorder=3)

for bar, val in zip(bars, ys):
    ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.5,
            f"{val}\n({val/len(face_counts)*100:.1f}%)",
            ha="center", va="bottom", fontsize=10, color=NAVY, fontweight="bold")

ax.set_title("Nombre de Visages Détectés par Frame", fontsize=12, fontweight="bold", color=NAVY)
ax.set_xlabel("Nombre de visages", color=BLUE)
ax.set_ylabel("Nombre de frames", color=BLUE)
ax.tick_params(colors=NAVY)
for sp in ax.spines.values(): sp.set_edgecolor(LBLUE)

plt.tight_layout()
plt.savefig(f"{OUTPUT_DIR}/distribution_visages.png", dpi=150, bbox_inches="tight")
plt.close()
print("distribution_visages.png ✔")

# ─── RÉSUMÉ ───────────────────────────────────────────────────────────────────
print(f"""
╔══════════════════════════════════════════════════════╗
║           RÉSUMÉ — ANALYSE SYSTÈME COMPLET           ║
╠══════════════════════════════════════════════════════╣
║  Frames analysées       : {len(labels_per_frame):<6} ║
║  Prédictions totales    : {len(raw_scores_all):<6}   ║
║  FPS moyen              : {np.mean(fps_values):.1f}  ║
║  Temps inférence moyen  : {np.mean(inference_times) 
                             if inference_times else 0:.1f} ms                   ║
║  Confiance moyenne      : {np.mean(confidence_values) if confidence_values else 0:.2f}                      ║
╠══════════════════════════════════════════════════════╣
║  Images générées dans → {OUTPUT_DIR}/          ║
║  ✔ score_brut_vs_lisse.png                           ║
║  ✔ distribution_confiance.png                        ║
║  ✔ timeline_labels.png                               ║
║  ✔ repartition_categories_pub.png                    ║
║  ✔ performances_systeme.png                          ║
║  ✔ distribution_visages.png                          ║
╚══════════════════════════════════════════════════════╝
""")
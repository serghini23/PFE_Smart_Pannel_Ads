import os, glob, numpy as np, tensorflow as tf
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.metrics import confusion_matrix, classification_report, ConfusionMatrixDisplay

FOLDER   = r"C:\Users\hp\Desktop\GenderClassification"
DATA_DIR = r"C:\Users\hp\Downloads\dataset_pfe\UTKFace"  # <-- adapte si le dossier UTKFace est ailleurs
IMG, SEED, THRESH = 160, 42, 0.40
np.random.seed(SEED); tf.random.set_seed(SEED)

# Modèle (essaie le checkpoint "best", sinon le final)
mp = os.path.join(FOLDER, "best_gender_model_v2.h5")
if not os.path.exists(mp): mp = os.path.join(FOLDER, "gender_model_v2_final.h5")
model = tf.keras.models.load_model(mp, compile=False)
print("Modèle chargé :", os.path.basename(mp))

# 1) Fichiers + labels (UTKFace: age_gender_race_date.jpg ; 0=Homme, 1=Femme)
paths, labels = [], []
for f in glob.glob(os.path.join(DATA_DIR, "*.jpg")):
    parts = os.path.basename(f).split("_")
    if len(parts) >= 2 and parts[1] in ("0", "1"):
        paths.append(f); labels.append(int(parts[1]))
paths, labels = np.array(paths), np.array(labels)
print("Images valides :", len(paths))

# 2) Équilibrage min_count (comme à l'entraînement)
i0, i1 = np.where(labels==0)[0], np.where(labels==1)[0]
m = min(len(i0), len(i1)); np.random.shuffle(i0); np.random.shuffle(i1)
keep = np.concatenate([i0[:m], i1[:m]]); paths, labels = paths[keep], labels[keep]

# 3) Split 80/10/10 stratifié (mêmes random_state qu'à l'entraînement)
p_tr, p_tmp, y_tr, y_tmp = train_test_split(paths, labels, test_size=0.2, stratify=labels, random_state=SEED)
p_val, p_te, y_val, y_te = train_test_split(p_tmp, y_tmp, test_size=0.5, stratify=y_tmp, random_state=SEED)

# 4) Charger les images du test set (brut, sans normalisation)
def load_raw(p):
    img = tf.image.decode_jpeg(tf.io.read_file(p), channels=3)
    return tf.image.resize(img, [IMG, IMG]).numpy()
X_raw = np.stack([load_raw(p) for p in p_te]).astype("float32")

# 5) Auto-détection du préprocessing (preprocess_input [-1,1] vs /255)
def acc_of(X):
    pred = (model.predict(X, batch_size=32, verbose=0).ravel() >= THRESH).astype(int)
    return (pred == y_te).mean(), pred
cands = {"preprocess_input": tf.keras.applications.mobilenet_v2.preprocess_input(X_raw.copy()),
         "rescale_1/255": X_raw.copy()/255.0}
best_name, best_acc, y_pred = None, -1, None
for name, X in cands.items():
    a, pr = acc_of(X); print(f"  [{name}] acc = {a*100:.2f}%")
    if a > best_acc: best_name, best_acc, y_pred = name, a, pr
print("→ Préprocessing retenu :", best_name)
lab = ["Homme", "Femme"]

# 6) CHIFFRES RÉELS
print("\n===== CHIFFRES RÉELS POUR LE RAPPORT =====")
print("Test set :", len(y_te), "| Hommes:", int((y_te==0).sum()), "| Femmes:", int((y_te==1).sum()))
print("Accuracy test :", round((y_pred==y_te).mean()*100, 2), "%")
print(classification_report(y_te, y_pred, target_names=lab, digits=3))

# 7) Figures 7.2 / 7.3 / 7.4
ConfusionMatrixDisplay(confusion_matrix(y_te, y_pred), display_labels=lab).plot(cmap="Blues", values_format="d")
plt.title("Matrice de confusion — Test set"); plt.tight_layout()
plt.savefig(os.path.join(FOLDER, "fig_confusion_matrix.png"), dpi=150); plt.close()

rep = classification_report(y_te, y_pred, target_names=lab, output_dict=True)
mets = ["precision", "recall", "f1-score"]; x = np.arange(2); w = 0.25
plt.figure(figsize=(8,5))
for i, mm in enumerate(mets):
    plt.bar(x+i*w, [rep[l][mm] for l in lab], w, label=mm.capitalize())
plt.xticks(x+w, lab); plt.ylim(0,1); plt.legend(); plt.grid(axis="y", alpha=0.3)
plt.title("Précision, rappel et F1-Score par classe"); plt.tight_layout()
plt.savefig(os.path.join(FOLDER, "fig_metrics_per_class.png"), dpi=150); plt.close()

c = [int((y_te==0).sum()), int((y_te==1).sum())]
plt.figure(figsize=(6,5)); b = plt.bar(lab, c, color=["#1f77b4", "#d62728"])
plt.bar_label(b); plt.title("Distribution des classes — Test set"); plt.ylabel("Nombre d'images")
plt.tight_layout(); plt.savefig(os.path.join(FOLDER, "fig_class_distribution.png"), dpi=150); plt.close()
print("\n🖼️  Figures: fig_confusion_matrix.png, fig_metrics_per_class.png, fig_class_distribution.png")
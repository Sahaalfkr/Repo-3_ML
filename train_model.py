"""
train_model.py – Latih model klasifikasi huruf isyarat dari pixel 28×28.
=========================================================================
Input  : data/dataset.npz  (X_train: pixel array, y_train: label)
Output : model/bisindo_model.pkl   (MLP classifier)
         model/label_map.npy       (mapping label → huruf)

Tidak perlu extract_landmarks.py lagi!
Model dilatih langsung dari pixel gambar tangan 28×28 grayscale.

Jalankan:
    python train_model.py
"""

import os
import sys
import numpy as np
import joblib
from sklearn.neural_network import MLPClassifier
from sklearn.model_selection import cross_val_score
from sklearn.metrics import classification_report, accuracy_score

# ─── Konfigurasi ─────────────────────────────────────────────────────────────
DATASET_FILE = os.path.join("data", "dataset.npz")
MODEL_DIR    = "model"
MODEL_FILE   = os.path.join(MODEL_DIR, "bisindo_model.pkl")
LABEL_FILE   = os.path.join(MODEL_DIR, "label_map.npy")
RANDOM_STATE = 42
# ─────────────────────────────────────────────────────────────────────────────

# Mapping label (0–25) ke huruf A–Z
# J=9 dan Z=25 tidak ada dalam dataset (membutuhkan gerakan)
LABEL_MAP = {i: chr(ord('A') + i) for i in range(26)}


def load_data():
    if not os.path.isfile(DATASET_FILE):
        print(f"[✗] Dataset tidak ditemukan: {DATASET_FILE}")
        print("     Jalankan dahulu: python download_dataset.py")
        sys.exit(1)

    data    = np.load(DATASET_FILE, allow_pickle=True)
    X_train = data["X_train"].astype(np.float32)
    y_train = data["y_train"].astype(np.int32)
    X_test  = data["X_test"].astype(np.float32)
    y_test  = data["y_test"].astype(np.int32)

    return X_train, y_train, X_test, y_test


def train():
    print("=" * 60)
    print("MELATIH MODEL SIGN LANGUAGE CLASSIFIER")
    print("=" * 60)
    print()

    # Muat data
    print("[1/3] Memuat dataset...")
    X_train, y_train, X_test, y_test = load_data()
    print(f"      Train: {len(X_train):,} | Test: {len(X_test):,}")
    print(f"      Input shape: {X_train.shape[1]} features (28×28 pixel)")

    unique_labels = np.unique(y_train)
    classes       = [LABEL_MAP.get(l, f"?{l}") for l in unique_labels]
    print(f"      Huruf yang dilatih: {classes}")
    print()

    # Latih model
    print("[2/3] Melatih MLPClassifier (Multilayer Perceptron)...")
    print("      Ini membutuhkan ~2–5 menit...")
    model = MLPClassifier(
        hidden_layer_sizes=(512, 256, 128),
        activation="relu",
        solver="adam",
        alpha=1e-4,
        batch_size=256,
        learning_rate="adaptive",
        max_iter=50,
        random_state=RANDOM_STATE,
        early_stopping=True,
        validation_fraction=0.1,
        n_iter_no_change=10,
        verbose=True,
    )
    model.fit(X_train, y_train)
    print()
    print("[✓] Pelatihan selesai!")

    # Evaluasi
    print()
    print("[3/3] Mengevaluasi model...")
    y_pred = model.predict(X_test)
    acc    = accuracy_score(y_test, y_pred)
    print(f"\n      Akurasi Test  : {acc:.2%}")

    print()
    print("Laporan per huruf:")
    print("-" * 55)
    target_names = [LABEL_MAP.get(l, str(l)) for l in unique_labels]
    print(classification_report(y_test, y_pred,
                                labels=unique_labels,
                                target_names=target_names))

    # Simpan model
    os.makedirs(MODEL_DIR, exist_ok=True)
    joblib.dump(model, MODEL_FILE)
    np.save(LABEL_FILE, unique_labels)

    print(f"[✓] Model disimpan ke  : {MODEL_FILE}")
    print(f"[✓] Label disimpan ke  : {LABEL_FILE}")

    return acc


if __name__ == "__main__":
    accuracy = train()
    print()
    if accuracy >= 0.85:
        print(f"[✓] Akurasi {accuracy:.1%} – Model siap digunakan!")
        print()
        print("Langkah berikutnya:")
        print("  python main.py")
    else:
        print(f"[!] Akurasi {accuracy:.1%} – Model kurang optimal.")
        print("    Coba jalankan lagi atau gunakan: python collect_data.py")

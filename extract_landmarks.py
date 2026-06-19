"""
extract_landmarks.py – Ekstrak landmark tangan dari gambar dataset menggunakan MediaPipe.

Input  : data/asl-alphabet/asl_alphabet_train/asl_alphabet_train/{A..Z}/
Output : data/landmarks.npz  (berisi array X, y, dan classes)

Jalankan:
    python extract_landmarks.py

Catatan:
    Proses ini membutuhkan waktu ~5–15 menit tergantung CPU.
    Secara default hanya mengambil 300 gambar per kelas untuk kecepatan.
    Ubah MAX_PER_CLASS untuk akurasi lebih tinggi (maks ~3000).
"""

import os
import sys
import cv2
import numpy as np
import mediapipe as mp
from tqdm import tqdm
from concurrent.futures import ThreadPoolExecutor, as_completed

# ─── Konfigurasi ─────────────────────────────────────────────────────────────
TRAIN_DIR     = os.path.join("data", "asl-alphabet",
                             "asl_alphabet_train", "asl_alphabet_train")
OUTPUT_FILE   = os.path.join("data", "landmarks.npz")
MAX_PER_CLASS = 300   # Naikkan ke 1000+ untuk akurasi lebih tinggi
VALID_CLASSES = [chr(c) for c in range(ord('A'), ord('Z') + 1)]  # A‑Z
NUM_THREADS   = 4     # Thread paralel untuk mempercepat ekstraksi
# ─────────────────────────────────────────────────────────────────────────────


def extract_from_image(image_path):
    """
    Baca satu gambar, deteksi tangan dengan MediaPipe, dan kembalikan
    63 nilai landmark (21 titik × 3 koordinat).

    Return (np.ndarray shape (63,)) atau None jika tangan tidak terdeteksi.
    """
    img = cv2.imread(image_path)
    if img is None:
        return None

    img_rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)

    with mp.solutions.hands.Hands(
        static_image_mode=True,
        max_num_hands=1,
        min_detection_confidence=0.5,
    ) as hands:
        result = hands.process(img_rgb)

    if result.multi_hand_landmarks:
        lm = result.multi_hand_landmarks[0]
        pts = np.array([[pt.x, pt.y, pt.z] for pt in lm.landmark])
        return pts.flatten()
    return None


def process_class(args):
    """Proses semua gambar untuk satu kelas (digunakan oleh thread pool)."""
    cls, cls_dir, label_idx, max_count = args
    images = [
        os.path.join(cls_dir, f)
        for f in os.listdir(cls_dir)
        if f.lower().endswith(('.jpg', '.jpeg', '.png'))
    ][:max_count]

    X_cls, y_cls = [], []
    for img_path in images:
        lm = extract_from_image(img_path)
        if lm is not None:
            X_cls.append(lm)
            y_cls.append(label_idx)

    return cls, X_cls, y_cls


def extract_all():
    if not os.path.isdir(TRAIN_DIR):
        print(f"[✗] Folder dataset tidak ditemukan: {TRAIN_DIR}")
        print("     Jalankan dahulu: python download_dataset.py")
        sys.exit(1)

    # Temukan kelas yang valid
    available = sorted([
        d for d in os.listdir(TRAIN_DIR)
        if os.path.isdir(os.path.join(TRAIN_DIR, d)) and d in VALID_CLASSES
    ])
    print(f"Kelas ditemukan ({len(available)}): {available}")
    print(f"Mengambil maks {MAX_PER_CLASS} gambar per kelas")
    print(f"Menggunakan {NUM_THREADS} thread paralel")
    print()

    tasks = [
        (cls, os.path.join(TRAIN_DIR, cls), idx, MAX_PER_CLASS)
        for idx, cls in enumerate(available)
    ]

    X_all, y_all = [], []
    with ThreadPoolExecutor(max_workers=NUM_THREADS) as executor:
        futures = {executor.submit(process_class, task): task[0] for task in tasks}
        with tqdm(total=len(tasks), desc="Mengekstrak landmark", unit="kelas") as pbar:
            for future in as_completed(futures):
                cls_name, X_cls, y_cls = future.result()
                X_all.extend(X_cls)
                y_all.extend(y_cls)
                pbar.set_postfix(kelas=cls_name, sampel=len(X_cls))
                pbar.update(1)

    X = np.array(X_all, dtype=np.float32)
    y = np.array(y_all, dtype=np.int32)
    classes = np.array(available)

    os.makedirs("data", exist_ok=True)
    np.savez_compressed(OUTPUT_FILE, X=X, y=y, classes=classes)

    print()
    print(f"[✓] Selesai! Total sampel  : {len(X)}")
    print(f"    Jumlah kelas            : {len(available)}")
    print(f"    Disimpan ke             : {OUTPUT_FILE}")

    # Tampilkan distribusi per kelas
    print()
    print("Distribusi per kelas:")
    for idx, cls in enumerate(available):
        count = int(np.sum(y == idx))
        bar = "█" * (count // 10)
        print(f"  {cls}: {count:4d}  {bar}")

    return OUTPUT_FILE


if __name__ == "__main__":
    output = extract_all()
    print()
    print("Langkah berikutnya:")
    print("  python train_model.py")

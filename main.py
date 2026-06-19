"""
main.py – Real-time Bisindo Sign Language Translator
=====================================================
Pipeline:
  Webcam → MediaPipe deteksi tangan → Crop ROI → Resize 28×28
  → Grayscale → Normalisasi → MLP Predict → Tampilkan huruf

Kontrol keyboard:
  SPACE     → tambah spasi (pisah kata)
  BACKSPACE → hapus huruf terakhir
  C         → bersihkan kata saat ini
  ENTER     → simpan kata ke kalimat & mulai kata baru
  Q / ESC   → keluar

Jalankan:
    python main.py
"""

import os
import sys
import cv2
import numpy as np
import joblib
import mediapipe as mp

from utils import (
    LABEL_MAP,
    DEBOUNCE_FRAMES,
    RESET_FRAMES,
    MIN_CONFIDENCE,
    preprocess_hand_roi,
    draw_hand_box,
    draw_ui,
)

# ─── Konfigurasi ─────────────────────────────────────────────────────────────
MODEL_FILE   = os.path.join("model", "bisindo_model.pkl")
LABEL_FILE   = os.path.join("model", "label_map.npy")
CAMERA_INDEX = 0       # Ganti ke 1 atau 2 jika kamera default tidak terbuka
WINDOW_NAME  = "Bisindo Sign Language Translator"
# ─────────────────────────────────────────────────────────────────────────────


def load_model():
    """Muat model dan daftar label yang dilatih."""
    if not os.path.isfile(MODEL_FILE):
        print(f"[✗] Model tidak ditemukan: {MODEL_FILE}")
        print("     Jalankan dulu:")
        print("       1. python download_dataset.py")
        print("       2. python train_model.py")
        sys.exit(1)

    model          = joblib.load(MODEL_FILE)
    trained_labels = np.load(LABEL_FILE, allow_pickle=True) if os.path.isfile(LABEL_FILE) else None

    print(f"[✓] Model dimuat: {MODEL_FILE}")
    if trained_labels is not None:
        letters = [LABEL_MAP.get(int(l), '?') for l in trained_labels]
        print(f"[✓] Huruf yang didukung: {letters}")
    return model, trained_labels


def predict(model, feat_vector):
    """
    Prediksi huruf dari vektor pixel 784-dim.
    Return: (huruf: str, confidence: float)
    """
    feat      = feat_vector.reshape(1, -1)
    proba     = model.predict_proba(feat)[0]
    class_idx = int(np.argmax(proba))

    # class_idx adalah posisi dalam model.classes_, bukan langsung label
    label     = int(model.classes_[class_idx])
    letter    = LABEL_MAP.get(label, '?')
    conf      = float(proba[class_idx])
    return letter, conf


def run():
    # ── Muat model ───────────────────────────────────────────────────────────
    model, trained_labels = load_model()

    # ── Inisialisasi MediaPipe Hands ─────────────────────────────────────────
    mp_hands  = mp.solutions.hands
    mp_draw   = mp.solutions.drawing_utils
    hands_sol = mp_hands.Hands(
        static_image_mode=False,
        max_num_hands=1,
        min_detection_confidence=0.65,
        min_tracking_confidence=0.60,
        model_complexity=1,
    )

    # ── Buka kamera ──────────────────────────────────────────────────────────
    cap = cv2.VideoCapture(CAMERA_INDEX)
    if not cap.isOpened():
        print(f"[✗] Kamera index {CAMERA_INDEX} tidak dapat dibuka.")
        print(f"    Coba ubah CAMERA_INDEX di main.py (contoh: CAMERA_INDEX = 1)")
        sys.exit(1)

    cap.set(cv2.CAP_PROP_FRAME_WIDTH,  1280)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)
    cap.set(cv2.CAP_PROP_FPS,          30)

    # ── Status aplikasi ───────────────────────────────────────────────────────
    word        = ""   # Kata yang sedang dirangkai huruf demi huruf
    sentence    = ""   # Kalimat dari kata-kata yang sudah di-ENTER

    # State debounce
    stable_letter = None
    stable_count  = 0
    last_added    = None   # Huruf terakhir yang ditambahkan ke kata
    absent_count  = 0      # Frame berturut-turut tanpa tangan
    just_added    = False  # Flag: baru saja menambah huruf

    print()
    print("=" * 55)
    print("  🤟  Bisindo Translator siap!")
    print("  Tunjukkan tangan ke kamera untuk mulai...")
    print("=" * 55)
    print()

    while True:
        ret, frame = cap.read()
        if not ret:
            print("[!] Tidak bisa membaca frame kamera.")
            break

        # Mirror (seperti cermin, lebih natural)
        frame = cv2.flip(frame, 1)

        # ── Proses MediaPipe ──────────────────────────────────────────────────
        rgb    = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        result = hands_sol.process(rgb)

        hand_present     = False
        predicted_letter = None
        confidence       = 0.0
        stable_progress  = 0.0

        if result.multi_hand_landmarks:
            hand_present = True
            absent_count = 0
            hand_lm      = result.multi_hand_landmarks[0]

            # Gambar landmark tangan
            mp_draw.draw_landmarks(
                frame, hand_lm, mp_hands.HAND_CONNECTIONS,
                mp_draw.DrawingSpec(color=(80, 200, 255), thickness=2, circle_radius=3),
                mp_draw.DrawingSpec(color=(0, 140, 200), thickness=2),
            )

            # Ekstrak ROI tangan → vektor pixel 784-dim
            feat = preprocess_hand_roi(frame, hand_lm, padding=30)

            if feat is not None:
                predicted_letter, confidence = predict(model, feat)

                # Gambar kotak di sekitar tangan
                draw_hand_box(frame, hand_lm,
                              letter=predicted_letter,
                              confidence=confidence,
                              padding=30)

                # ── Logika debounce ───────────────────────────────────────────
                if confidence >= MIN_CONFIDENCE:
                    if predicted_letter == stable_letter:
                        stable_count += 1
                    else:
                        stable_letter = predicted_letter
                        stable_count  = 1
                        just_added    = False

                    stable_progress = min(stable_count / DEBOUNCE_FRAMES, 1.0)

                    # Tambahkan huruf jika stabil dan belum baru ditambahkan
                    if (stable_count >= DEBOUNCE_FRAMES
                            and predicted_letter != last_added
                            and not just_added):
                        word         += predicted_letter
                        last_added    = predicted_letter
                        just_added    = True
                        stable_count  = DEBOUNCE_FRAMES  # jaga di batas
                        print(f"  [{predicted_letter}]  →  Kata: {word!r}")

                else:
                    # Confidence rendah → reset
                    stable_letter = None
                    stable_count  = 0
                    stable_progress = 0.0
                    just_added    = False

        else:
            # Tidak ada tangan
            absent_count  += 1
            stable_count   = 0
            stable_progress = 0.0

            if absent_count >= RESET_FRAMES:
                last_added = None
                just_added = False
                if absent_count == RESET_FRAMES:
                    stable_letter = None

        # ── Gambar UI ─────────────────────────────────────────────────────────
        frame = draw_ui(
            frame,
            predicted_letter=predicted_letter if hand_present else None,
            confidence=confidence,
            word=word,
            stable_progress=stable_progress,
            hand_present=hand_present,
        )

        # Tampilkan kalimat penuh di bawah panel (jika ada)
        if sentence:
            h = frame.shape[0]
            cv2.putText(frame,
                        f'Kalimat: "{sentence}"',
                        (15, h - 48),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.62,
                        (200, 200, 255), 1, cv2.LINE_AA)

        # ── Tangkap keyboard ──────────────────────────────────────────────────
        key = cv2.waitKey(1) & 0xFF

        if key in (ord('q'), 27):                    # Q / ESC → keluar
            print("\nKeluar.")
            break

        elif key == 32:                               # SPACE → spasi
            word      += " "
            last_added = None
            just_added = False
            print(f"  [SPACE]  →  Kata: {word!r}")

        elif key in (8, 127):                         # BACKSPACE / DELETE
            if word:
                word = word[:-1]
                last_added = None
                just_added = False
                print(f"  [BKSP]   →  Kata: {word!r}")

        elif key in (ord('c'), ord('C')):             # C → bersihkan kata
            word       = ""
            last_added = None
            just_added = False
            print("  [C] Kata dibersihkan.")

        elif key == 13:                               # ENTER → simpan ke kalimat
            if word.strip():
                sentence += (" " if sentence else "") + word.strip()
                print(f"  [ENTER]  →  Kalimat: {sentence!r}")
            word       = ""
            last_added = None
            just_added = False

        cv2.imshow(WINDOW_NAME, frame)

    # ── Cleanup ───────────────────────────────────────────────────────────────
    cap.release()
    hands_sol.close()
    cv2.destroyAllWindows()

    # Tampilkan hasil akhir
    final = []
    if word.strip():
        final.append(f"Kata terakhir : {word.strip()}")
    if sentence:
        final.append(f"Kalimat penuh : {sentence}")
    if final:
        print()
        print("=" * 55)
        for line in final:
            print(f"  {line}")
        print("=" * 55)


if __name__ == "__main__":
    run()

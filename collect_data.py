"""
collect_data.py – Kumpulkan data training LANGSUNG dari kamera Anda.
====================================================================
TIDAK perlu internet, Kaggle, atau dataset eksternal.

Cara kerja:
  • Untuk setiap huruf A–Z, layar menampilkan huruf tersebut
  • Anda menunjukkan bentuk tangan huruf itu ke kamera
  • Setelah SPACE ditekan, sistem merekam 100 sampel landmark
  • Setelah semua huruf selesai, model langsung dilatih

Jalankan:
    python collect_data.py

Setelah selesai, langsung jalankan:
    python main.py
"""

import os
import sys
import cv2
import numpy as np
import mediapipe as mp
from tqdm import tqdm

# ─── Konfigurasi ─────────────────────────────────────────────────────────────
SAMPLES_PER_LETTER = 200   # Sampel per huruf (lebih banyak = lebih akurat)
COUNTDOWN_SEC      = 3     # Hitung mundur sebelum rekam
OUTPUT_FILE        = os.path.join("data", "landmarks.npz")
CAMERA_INDEX       = 0
LETTERS            = [chr(c) for c in range(ord('A'), ord('Z') + 1)]
# ─────────────────────────────────────────────────────────────────────────────

mp_hands  = mp.solutions.hands
mp_draw   = mp.solutions.drawing_utils


def show_instruction(frame, letter, phase, count=0, total=0, countdown=0):
    """Gambar UI panduan di frame."""
    h, w = frame.shape[:2]

    # Background gelap semi-transparan di atas
    overlay = frame.copy()
    cv2.rectangle(overlay, (0, 0), (w, 160), (10, 10, 20), -1)
    cv2.addWeighted(overlay, 0.80, frame, 0.20, 0, frame)

    # Huruf besar di tengah kiri
    cv2.putText(frame, letter, (30, 140),
                cv2.FONT_HERSHEY_DUPLEX, 5.0, (0, 230, 130), 6, cv2.LINE_AA)

    if phase == "READY":
        cv2.putText(frame, f"Siapkan tangan Anda untuk huruf: {letter}", (200, 50),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 255), 2, cv2.LINE_AA)
        cv2.putText(frame, "Tekan  [SPACE]  untuk mulai merekam", (200, 95),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.75, (0, 230, 130), 2, cv2.LINE_AA)
        cv2.putText(frame, "Tekan  [S]  untuk lewati huruf ini", (200, 130),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.55, (160, 160, 160), 1, cv2.LINE_AA)

    elif phase == "COUNTDOWN":
        cv2.putText(frame, f"Bersiap... {countdown}", (200, 90),
                    cv2.FONT_HERSHEY_SIMPLEX, 1.5, (0, 220, 255), 3, cv2.LINE_AA)

    elif phase == "RECORDING":
        progress = count / total
        bar_x, bar_w = 200, w - 230
        cv2.rectangle(frame, (bar_x, 60), (bar_x + bar_w, 90), (40, 40, 50), -1)
        cv2.rectangle(frame, (bar_x, 60), (bar_x + int(bar_w * progress), 90),
                      (0, 200, 100), -1)
        cv2.putText(frame, f"Merekam... {count}/{total}", (bar_x, 52),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.75, (255, 255, 255), 2, cv2.LINE_AA)
        cv2.putText(frame, "Tahan posisi tangan Anda!", (bar_x, 118),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 230, 130), 1, cv2.LINE_AA)

    elif phase == "DONE":
        cv2.putText(frame, f"[OK] {letter} selesai!", (200, 80),
                    cv2.FONT_HERSHEY_SIMPLEX, 1.0, (0, 230, 130), 2, cv2.LINE_AA)

    # Progress huruf di bawah
    overlay2 = frame.copy()
    cv2.rectangle(overlay2, (0, h - 35), (w, h), (10, 10, 20), -1)
    cv2.addWeighted(overlay2, 0.75, frame, 0.25, 0, frame)
    cv2.putText(frame, f"[Q] Keluar dan simpan data yang sudah ada",
                (15, h - 12), cv2.FONT_HERSHEY_SIMPLEX, 0.42, (140, 140, 140), 1, cv2.LINE_AA)

    return frame


def collect():
    cap = cv2.VideoCapture(CAMERA_INDEX)
    if not cap.isOpened():
        print(f"[✗] Kamera {CAMERA_INDEX} tidak dapat dibuka.")
        sys.exit(1)

    cap.set(cv2.CAP_PROP_FRAME_WIDTH,  1280)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)

    os.makedirs("data", exist_ok=True)

    # Muat data yang sudah ada (jika ada, untuk melanjutkan)
    X_all, y_all, done_classes = [], [], []
    if os.path.isfile(OUTPUT_FILE):
        existing = np.load(OUTPUT_FILE, allow_pickle=True)
        X_all    = list(existing["X"])
        y_all    = list(existing["y"])
        done_classes = list(existing.get("classes", np.array([])))
        print(f"[✓] Melanjutkan dari data sebelumnya: {len(X_all)} sampel, kelas: {done_classes}")

    hands = mp_hands.Hands(
        static_image_mode=False,
        max_num_hands=1,
        min_detection_confidence=0.65,
        min_tracking_confidence=0.60,
    )

    print()
    print("╔══════════════════════════════════════════════════════╗")
    print("║     PENGUMPULAN DATA – BISINDO A–Z                  ║")
    print("║  Tunjukkan setiap huruf ke kamera, tekan SPACE      ║")
    print("╚══════════════════════════════════════════════════════╝")
    print()

    classes_collected = list(done_classes) if done_classes else []

    for letter_idx, letter in enumerate(LETTERS):
        if letter in done_classes:
            print(f"  [{letter}] Sudah ada, dilewati.")
            continue

        label_idx = LETTERS.index(letter)
        samples   = []
        phase     = "READY"
        countdown_val = COUNTDOWN_SEC
        last_sec  = -1

        print(f"\nHuruf [{letter_idx + 1}/26]: {letter}")

        while True:
            ret, frame = cap.read()
            if not ret:
                break

            frame    = cv2.flip(frame, 1)
            rgb      = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            result   = hands.process(rgb)

            # Gambar landmark
            if result.multi_hand_landmarks:
                mp_draw.draw_landmarks(
                    frame,
                    result.multi_hand_landmarks[0],
                    mp_hands.HAND_CONNECTIONS,
                )

            if phase == "RECORDING":
                # Rekam sampel
                if result.multi_hand_landmarks:
                    lm  = result.multi_hand_landmarks[0]
                    pts = np.array([[p.x, p.y, p.z] for p in lm.landmark]).flatten()
                    samples.append(pts)

                frame = show_instruction(frame, letter, phase,
                                         count=len(samples), total=SAMPLES_PER_LETTER)

                if len(samples) >= SAMPLES_PER_LETTER:
                    phase = "DONE"
                    frame = show_instruction(frame, letter, phase)
                    cv2.imshow("Kumpulkan Data", frame)
                    cv2.waitKey(800)
                    break

            elif phase == "COUNTDOWN":
                import time
                cur_sec = int(countdown_val - time.time() + countdown_start)
                if cur_sec != last_sec:
                    last_sec = cur_sec
                countdown_remaining = max(0, int(countdown_start + COUNTDOWN_SEC - __import__("time").time()))
                frame = show_instruction(frame, letter, phase, countdown=countdown_remaining)
                if countdown_remaining <= 0:
                    phase = "RECORDING"

            else:  # READY
                frame = show_instruction(frame, letter, phase)

            cv2.imshow("Kumpulkan Data", frame)
            key = cv2.waitKey(1) & 0xFF

            if key == ord('q') or key == 27:
                print("\n[!] Dihentikan. Menyimpan data yang sudah ada...")
                if X_all:
                    _save(X_all, y_all, classes_collected)
                cap.release()
                hands.close()
                cv2.destroyAllWindows()
                print(f"\nData disimpan. Jalankan lagi untuk melanjutkan.")
                sys.exit(0)

            elif key == 32 and phase == "READY":  # SPACE → mulai countdown
                import time
                phase = "COUNTDOWN"
                countdown_start = time.time()

            elif key == ord('s') or key == ord('S'):  # S → lewati
                print(f"  [{letter}] Dilewati.")
                samples = []
                break

        # Simpan sampel huruf ini
        if len(samples) > 0:
            for s in samples:
                X_all.append(s)
                y_all.append(label_idx)
            classes_collected.append(letter)

            # Simpan sementara setiap huruf (agar tidak hilang jika berhenti)
            _save(X_all, y_all, classes_collected)
            print(f"  [{letter}] ✓ {len(samples)} sampel tersimpan | Total: {len(X_all)}")

    hands.close()
    cap.release()
    cv2.destroyAllWindows()

    if X_all:
        print()
        print(f"[✓] Pengumpulan data selesai!")
        print(f"    Total sampel : {len(X_all)}")
        print(f"    Kelas        : {classes_collected}")
        print(f"    Disimpan ke  : {OUTPUT_FILE}")
        print()
        print("Langkah berikutnya:")
        print("  python train_model.py")
        print("  python main.py")
    else:
        print("[!] Tidak ada data yang dikumpulkan.")


def _save(X_all, y_all, classes_collected):
    """Simpan data ke file npz."""
    np.savez_compressed(
        OUTPUT_FILE,
        X=np.array(X_all, dtype=np.float32),
        y=np.array(y_all, dtype=np.int32),
        classes=np.array(classes_collected),
    )


if __name__ == "__main__":
    collect()

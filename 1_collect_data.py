import cv2
import numpy as np
import os
from utils import mediapipe_detection, draw_styled_landmarks, extract_keypoints, mp_hands

# Path tempat menyimpan dataset
DATA_PATH = os.path.join('dataset')

# Jumlah frame yang akan direkam dalam 1 kali take (1 sequence = sekitar 1 detik)
SEQUENCE_LENGTH = 30

def collect_data():
    # 1. Meminta input dari user untuk nama label/kata/huruf
    label_name = input("Masukkan nama label/gesture (contoh: Halo, A, B): ")
    
    # 2. Buat direktori jika belum ada
    os.makedirs(os.path.join(DATA_PATH, label_name), exist_ok=True)
    
    # Menghitung jumlah file yang sudah ada untuk menentukan urutan berikutnya
    existing_files = os.listdir(os.path.join(DATA_PATH, label_name))
    start_seq = len([f for f in existing_files if f.endswith('.npy')])
    
    print(f"\nLabel: '{label_name}'")
    print(f"Total data saat ini: {start_seq} sequence")
    print(f"-> Tekan SPACE untuk merekam 1 sequence baru ({SEQUENCE_LENGTH} frame).")
    print("-> Tekan ESC untuk keluar dari program.\n")
    
    cap = cv2.VideoCapture(0)
    
    # Set resolusi kamera (opsional)
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)

    sequence_count = start_seq
    
    with mp_hands.Hands(min_detection_confidence=0.5, min_tracking_confidence=0.5) as hands:
        while cap.isOpened():
            ret, frame = cap.read()
            if not ret:
                print("Gagal membaca kamera.")
                break
                
            # Mirror frame untuk mempermudah user (selfie view)
            frame = cv2.flip(frame, 1)
            
            # Deteksi MediaPipe
            image, results = mediapipe_detection(frame, hands)
            draw_styled_landmarks(image, results)
            
            # Teks UI standar
            cv2.putText(image, f"Label: {label_name} | Total: {sequence_count}", (15, 35), 
                        cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2, cv2.LINE_AA)
            cv2.putText(image, "Tekan SPACE untuk rekam sequence baru", (15, 75), 
                        cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 0, 0), 2, cv2.LINE_AA)
            
            cv2.imshow('Kamera Koleksi Data', image)
            
            key = cv2.waitKey(10) & 0xFF
            
            # Keluar jika tekan ESC
            if key == 27: 
                print("Keluar dari mode pengumpulan data.")
                break
                
            # Merekam data jika tekan SPACE
            elif key == 32: 
                print(f"Merekam sequence {sequence_count}...")
                sequence_data = []
                
                # Loop untuk merekam frame sebanyak SEQUENCE_LENGTH
                for frame_num in range(SEQUENCE_LENGTH):
                    ret, frame = cap.read()
                    frame = cv2.flip(frame, 1)
                    
                    image, results = mediapipe_detection(frame, hands)
                    draw_styled_landmarks(image, results)
                    
                    # UI Pemberitahuan Sedang Merekam
                    if frame_num == 0:
                        cv2.putText(image, 'MEREKAM... Mulai!', (120, 200), 
                                   cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 4, cv2.LINE_AA)
                    else:
                        cv2.putText(image, f'Merekam Frame {frame_num}/{SEQUENCE_LENGTH}', (120, 200), 
                                   cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 0, 255), 4, cv2.LINE_AA)
                    
                    cv2.imshow('Kamera Koleksi Data', image)
                    cv2.waitKey(10) # Beri jeda sedikit antar frame
                    
                    # Ekstrak keypoints dari frame saat ini
                    keypoints = extract_keypoints(results)
                    sequence_data.append(keypoints)
                    
                # Simpan array menjadi file .npy
                npy_path = os.path.join(DATA_PATH, label_name, f"{sequence_count}.npy")
                np.save(npy_path, sequence_data)
                
                sequence_count += 1
                print(f"Berhasil menyimpan {npy_path}")
                
    cap.release()
    cv2.destroyAllWindows()

if __name__ == '__main__':
    collect_data()

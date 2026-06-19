import cv2
import numpy as np
import os
import pickle
from utils import mediapipe_detection, draw_styled_landmarks, extract_keypoints, mp_hands

def realtime_translation():
    # 1. Validasi keberadaan model
    if not os.path.exists('action_model.pkl') or not os.path.exists('actions.npy'):
        print("Model belum dilatih! Jalankan 2_train_model.py terlebih dahulu.")
        return

    # 2. Load model (Scikit-Learn Random Forest) dan label
    with open('action_model.pkl', 'rb') as f:
        model = pickle.load(f)
        
    actions = np.load('actions.npy', allow_pickle=True)
    
    print(f"Model berhasil dimuat. Siap menerjemahkan: {actions}")

    SEQUENCE_LENGTH = 30
    
    # Variabel untuk rolling window dan stabilitas prediksi
    sequence = []
    sentence = []
    predictions = []
    threshold = 0.5 # Random forest probability threshold
    
    cap = cv2.VideoCapture(0)
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)

    print("\n-> Sistem berjalan. Arahkan tangan Anda ke kamera.")
    print("-> Tekan ESC untuk keluar.")

    with mp_hands.Hands(min_detection_confidence=0.5, min_tracking_confidence=0.5) as hands:
        while cap.isOpened():
            ret, frame = cap.read()
            if not ret: break
            
            # Mirror kamera
            frame = cv2.flip(frame, 1)
            
            # MediaPipe
            image, results = mediapipe_detection(frame, hands)
            draw_styled_landmarks(image, results)
            
            # Ekstrak fitur & masukkan ke dalam sekuens
            keypoints = extract_keypoints(results)
            sequence.append(keypoints)
            
            # Batasi panjang sekuens menjadi 30 (rolling window)
            sequence = sequence[-SEQUENCE_LENGTH:]
            
            # Jika buffer sudah penuh (30 frame), lakukan prediksi
            if len(sequence) == SEQUENCE_LENGTH:
                # Scikit-learn butuh input 2D dengan shape (n_samples, n_features)
                # n_features = 30 * 126 = 3780
                flat_sequence = np.array(sequence).flatten()
                
                # Prediksi probabilitas
                res_proba = model.predict_proba([flat_sequence])[0]
                pred_index = np.argmax(res_proba)
                predictions.append(pred_index)
                
                # Logika Voting / Stabilitas Output
                # Cek apakah 15 frame terakhir mayoritas prediksinya SAMA
                # Ini menghindari "flickering" jika model bingung sepersekian detik
                if np.unique(predictions[-15:])[0] == pred_index: 
                    # Pastikan nilainya melebihi ambang batas keyakinan
                    if res_proba[pred_index] > threshold: 
                        predicted_word = actions[pred_index]
                        
                        if len(sentence) > 0: 
                            # Jika kata yg diprediksi beda dengan kata terakhir, tambahkan
                            if predicted_word != sentence[-1]:
                                sentence.append(predicted_word)
                        else:
                            sentence.append(predicted_word)

                # Batasi tampilan kalimat maksimal 5 kata terakhir
                if len(sentence) > 5: 
                    sentence = sentence[-5:]

            # UI - Kotak background untuk teks
            cv2.rectangle(image, (0, 0), (640, 50), (245, 117, 16), -1)
            
            # UI - Teks kalimat hasil terjemahan
            cv2.putText(image, ' '.join(sentence), (10, 35), 
                           cv2.FONT_HERSHEY_SIMPLEX, 1, (255, 255, 255), 2, cv2.LINE_AA)
            
            cv2.imshow('BISINDO Real-time Translator', image)
            
            # Tekan ESC untuk keluar
            if cv2.waitKey(10) & 0xFF == 27:
                break
                
    cap.release()
    cv2.destroyAllWindows()

if __name__ == '__main__':
    realtime_translation()

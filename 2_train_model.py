import os
import numpy as np
import pickle
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score

DATA_PATH = os.path.join('dataset')
SEQUENCE_LENGTH = 30

def train_model():
    # 1. Validasi keberadaan dataset
    if not os.path.exists(DATA_PATH):
        print("Dataset belum ada. Jalankan 1_collect_data.py terlebih dahulu.")
        return

    # Ambil nama-nama folder sebagai nama class/action
    actions = np.array([f.name for f in os.scandir(DATA_PATH) if f.is_dir()])
    
    if len(actions) == 0:
        print("Folder dataset kosong. Kumpulkan data terlebih dahulu.")
        return
        
    print(f"Mendeteksi {len(actions)} kategori: {actions}")

    label_map = {label:num for num, label in enumerate(actions)}

    # 2. Load dataset ke dalam memori
    sequences, labels = [], []
    for action in actions:
        action_path = os.path.join(DATA_PATH, action)
        for sequence_file in os.listdir(action_path):
            if sequence_file.endswith('.npy'):
                res = np.load(os.path.join(action_path, sequence_file))
                
                # Memastikan ukuran sekuens benar
                if res.shape == (SEQUENCE_LENGTH, 126):
                    # Flatten sequence dari (30, 126) menjadi 1D array (3780,) untuk Random Forest
                    sequences.append(res.flatten())
                    labels.append(label_map[action])
                else:
                    print(f"Mengabaikan {sequence_file} karena shape tidak sesuai: {res.shape}")

    if len(sequences) == 0:
        print("Tidak ada file .npy yang valid untuk dilatih.")
        return

    X = np.array(sequences)
    y = np.array(labels)

    print(f"Total data siap latih: {X.shape[0]} sequence")
    
    if len(X) < 2:
        print("Data terlalu sedikit. Kumpulkan lebih banyak data (minimal 2 sequence).")
        return

    # 3. Split data (90% Train, 10% Test)
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.1, random_state=42)

    # 4. Bangun Arsitektur Model (Random Forest Classifier)
    # Random forest sangat tangguh untuk data tabular/flattened seperti ini tanpa butuh instalasi TensorFlow yang berat
    model = RandomForestClassifier(n_estimators=100, random_state=42, n_jobs=-1)

    print("\n--- Mulai proses training ---")
    
    # 5. Proses Latih
    model.fit(X_train, y_train)

    # Evaluasi Akurasi
    y_pred = model.predict(X_test)
    acc = accuracy_score(y_test, y_pred)
    print(f"Akurasi Model pada Test Set: {acc * 100:.2f}%")

    # 6. Simpan Model menggunakan Pickle
    with open('action_model.pkl', 'wb') as f:
        pickle.dump(model, f)
    
    # Simpan nama aksi (label) juga, agar script translate tahu mapping-nya
    np.save('actions.npy', actions)

    print("\nModel berhasil disimpan sebagai action_model.pkl")
    print("Daftar label disimpan sebagai actions.npy")

if __name__ == '__main__':
    train_model()

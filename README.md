# 🤟 Bisindo Sign Language Translator

Sistem penerjemah bahasa isyarat **real-time** via webcam.
Tunjukkan bentuk tangan huruf A–Z → sistem merangkai menjadi kata → lalu kalimat.

> ✅ **Tidak perlu Kaggle**
> ✅ **Tidak perlu akun apapun**
> ✅ **Dataset otomatis diunduh dari Hugging Face (~5 MB)**

---

## ⚡ Cara Menjalankan (Satu Perintah)

```bash
cd /Users/chronicle/.gemini/antigravity/scratch/bisindo_translator
python setup.py
```

Script ini otomatis:
1. Install semua dependensi Python
2. Download dataset dari Hugging Face (gratis, tanpa login)
3. Latih model (~2–5 menit)
4. Buka kamera & jalankan aplikasi

---

## 📋 Cara Manual (Langkah demi Langkah)

```bash
# Langkah 1 – Install dependensi
pip install -r requirements.txt

# Langkah 2 – Download dataset (tanpa akun)
python download_dataset.py

# Langkah 3 – Latih model
python train_model.py

# Langkah 4 – Jalankan aplikasi
python main.py
```

---

## 🎮 Kontrol Keyboard

| Tombol | Fungsi |
|--------|--------|
| `SPACE` | Tambah spasi (pisah kata) |
| `BACKSPACE` | Hapus huruf terakhir |
| `C` | Bersihkan kata saat ini |
| `ENTER` | Simpan kata ke kalimat, mulai kata baru |
| `Q` / `ESC` | Keluar |

---

## 💡 Cara Kerja

```
Webcam Frame
    ↓
MediaPipe Hands → Deteksi 21 landmark tangan
    ↓
Bounding Box → Crop area tangan dari frame
    ↓
Grayscale + Resize 28×28 + Normalisasi
    ↓
MLP (512→256→128) → Prediksi huruf + confidence
    ↓
Debounce (~20 frame / ~0.67 detik stabil) → Tambah ke kata
    ↓
A → AP → API   →   [ENTER]   →   Kalimat: "API"
```

---

## 📦 Dataset

**Sign Language MNIST** — diunduh otomatis dari Hugging Face
- 27.455 gambar training + 7.172 testing
- 24 huruf (A–Z, kecuali J dan Z yang butuh gerakan)
- Ukuran file: ~5 MB

---

## 🔧 Tips & Troubleshooting

**Kamera tidak terbuka?**
```python
# Di main.py, ubah:
CAMERA_INDEX = 1   # Coba 0, 1, atau 2
```

**Prediksi tidak akurat?**
- Pastikan pencahayaan cukup terang
- Latar belakang polos lebih baik
- Posisikan tangan agar terlihat jelas

**Huruf ditambahkan terlalu cepat/lambat?**
```python
# Di utils.py, ubah:
DEBOUNCE_FRAMES = 20   # Naikan = lebih lambat, Turunkan = lebih cepat
```

**Ingin latih ulang model?**
```bash
python setup.py --retrain
```

---

## 📁 Struktur File

```
bisindo_translator/
├── setup.py              ← MULAI DI SINI (jalankan sekali)
├── requirements.txt      ← Dependensi Python
├── download_dataset.py   ← Download dari Hugging Face
├── train_model.py        ← Latih MLP classifier
├── main.py               ← Aplikasi real-time webcam
├── utils.py              ← Fungsi bantuan
└── collect_data.py       ← Alternatif: kumpul data sendiri
```

"""
download_dataset.py – Unduh Sign Language MNIST dari Hugging Face.
==================================================================
✅ TIDAK perlu akun Kaggle
✅ TIDAK perlu API key apapun
✅ Langsung download otomatis

Dataset : Sign Language MNIST (24 huruf A–Y, kecuali J & Z yg butuh gerakan)
Sumber  : https://huggingface.co/datasets/sign_language_mnist
Ukuran  : ~5 MB (sangat kecil!)

Jalankan:
    python download_dataset.py
"""

import os
import sys
import numpy as np

OUTPUT_FILE = os.path.join("data", "dataset.npz")


def check_already_downloaded():
    if os.path.isfile(OUTPUT_FILE):
        data = np.load(OUTPUT_FILE, allow_pickle=True)
        if "X_train" in data and "y_train" in data:
            print(f"[✓] Dataset sudah ada: {OUTPUT_FILE}")
            print(f"    Train: {len(data['X_train'])} | Test: {len(data['X_test'])}")
            return True
    return False


def download_from_huggingface():
    """Unduh via Hugging Face datasets library (tidak butuh login)."""
    print("Mengunduh dari Hugging Face Hub...")
    try:
        from datasets import load_dataset
    except ImportError:
        print("[!] Memasang 'datasets'...")
        os.system(f"{sys.executable} -m pip install datasets -q")
        from datasets import load_dataset

    # Nonaktifkan progress bar verbose dari datasets
    import datasets as hf_datasets
    hf_datasets.disable_progress_bar()

    ds = load_dataset("sign_language_mnist", trust_remote_code=True)

    print("Memproses data training...")
    train_split = ds["train"]
    test_split  = ds["test"]

    # Deteksi format: apakah berupa 'image' PIL atau kolom pixel_*
    if "image" in train_split.features:
        # Format PIL Image
        import numpy as np
        X_train = np.array([np.array(img).flatten() for img in train_split["image"]], dtype=np.float32)
        y_train = np.array(train_split["label"], dtype=np.int32)
        X_test  = np.array([np.array(img).flatten() for img in test_split["image"]],  dtype=np.float32)
        y_test  = np.array(test_split["label"],  dtype=np.int32)
    else:
        # Format kolom pixel_1, pixel_2, ..., pixel_784
        import pandas as pd
        pixel_cols = [c for c in train_split.column_names if c.startswith("pixel")]
        pixel_cols.sort(key=lambda x: int(x.split("_")[1]))

        df_train = train_split.to_pandas()
        df_test  = test_split.to_pandas()

        X_train = df_train[pixel_cols].values.astype(np.float32)
        y_train = df_train["label"].values.astype(np.int32)
        X_test  = df_test[pixel_cols].values.astype(np.float32)
        y_test  = df_test["label"].values.astype(np.int32)

    return X_train, y_train, X_test, y_test


def download_from_csv_fallback():
    """
    Fallback: unduh CSV dari URL publik di GitHub jika HuggingFace gagal.
    Data format: label,pixel1,pixel2,...,pixel784
    """
    import urllib.request
    import io

    URLS = [
        # URL-1: dphi-official mirror
        (
            "https://raw.githubusercontent.com/dphi-official/Datasets/master/sign_language/sign_mnist_train.csv",
            "https://raw.githubusercontent.com/dphi-official/Datasets/master/sign_language/sign_mnist_test.csv",
        ),
        # URL-2: alternatif mirror lain
        (
            "https://storage.googleapis.com/kagglesdsdata/datasets/3258/5765/sign_mnist_train/sign_mnist_train.csv",
            "https://storage.googleapis.com/kagglesdsdata/datasets/3258/5765/sign_mnist_test/sign_mnist_test.csv",
        ),
    ]

    for train_url, test_url in URLS:
        try:
            print(f"  Mencoba URL: {train_url[:60]}...")
            import pandas as pd

            train_csv = urllib.request.urlopen(train_url, timeout=30).read()
            test_csv  = urllib.request.urlopen(test_url,  timeout=30).read()

            df_train = pd.read_csv(io.BytesIO(train_csv))
            df_test  = pd.read_csv(io.BytesIO(test_csv))

            label_col  = "label"
            pixel_cols = [c for c in df_train.columns if c != label_col]

            X_train = df_train[pixel_cols].values.astype(np.float32)
            y_train = df_train[label_col].values.astype(np.int32)
            X_test  = df_test[pixel_cols].values.astype(np.float32)
            y_test  = df_test[label_col].values.astype(np.int32)

            print("  Berhasil dari URL fallback!")
            return X_train, y_train, X_test, y_test

        except Exception as e:
            print(f"  Gagal: {e}")
            continue

    return None


def download():
    if check_already_downloaded():
        return True

    os.makedirs("data", exist_ok=True)

    print("=" * 60)
    print("MENGUNDUH SIGN LANGUAGE DATASET (TANPA AKUN/API KEY)")
    print("=" * 60)
    print()

    result = None

    # Coba HuggingFace terlebih dahulu
    try:
        result = download_from_huggingface()
        print("[✓] Berhasil dari Hugging Face!")
    except Exception as e:
        print(f"[!] HuggingFace gagal: {e}")
        print("    Mencoba URL fallback...")
        result = download_from_csv_fallback()

    if result is None:
        print()
        print("[✗] Semua sumber gagal. Periksa koneksi internet Anda.")
        print("    Atau jalankan: python collect_data.py (kumpul data sendiri dari kamera)")
        return False

    X_train, y_train, X_test, y_test = result

    # Normalisasi 0–1
    X_train = X_train / 255.0
    X_test  = X_test  / 255.0

    np.savez_compressed(OUTPUT_FILE,
                        X_train=X_train, y_train=y_train,
                        X_test=X_test,   y_test=y_test)

    # Hitung kelas yang ada
    unique_labels = np.unique(y_train)
    LABEL_MAP = {i: chr(ord('A') + i) for i in range(26)}
    classes = [LABEL_MAP[l] for l in unique_labels]

    print()
    print(f"[✓] Dataset berhasil disimpan ke: {OUTPUT_FILE}")
    print(f"    Train : {len(X_train):,} sampel")
    print(f"    Test  : {len(X_test):,} sampel")
    print(f"    Huruf : {classes}")
    print()
    print("Catatan: Huruf J dan Z tidak ada dalam dataset ini")
    print("         karena keduanya membutuhkan gerakan (bukan pose statis).")
    return True


if __name__ == "__main__":
    ok = download()
    if ok:
        print()
        print("Langkah berikutnya:")
        print("  python train_model.py")
    else:
        sys.exit(1)

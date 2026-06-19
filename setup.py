"""
setup.py – Skrip setup otomatis Bisindo Sign Language Translator.
=================================================================
Pipeline (3 langkah saja, TANPA Kaggle):
  1. pip install dependensi
  2. Download dataset dari Hugging Face (gratis, tanpa akun)
  3. Latih model
  4. Jalankan aplikasi

Jalankan sekali untuk setup penuh:
    python setup.py

Atau langsung jalankan aplikasi (jika sudah pernah setup):
    python setup.py --run-only
"""

import os
import sys
import subprocess
import argparse


def run_cmd(cmd, label=""):
    print()
    print(f"{'─' * 60}")
    print(f"  {label or ' '.join(cmd)}")
    print(f"{'─' * 60}")
    result = subprocess.run(cmd, capture_output=False)
    if result.returncode != 0:
        print(f"\n[✗] Perintah gagal (kode: {result.returncode})")
        sys.exit(result.returncode)


def step_install():
    print("\n[LANGKAH 1/3] Memasang dependensi Python...")
    run_cmd(
        [sys.executable, "-m", "pip", "install", "-r", "requirements.txt", "-q"],
        "pip install -r requirements.txt"
    )
    print("[✓] Dependensi terpasang.")


def step_download():
    if os.path.isfile(os.path.join("data", "dataset.npz")):
        print("\n[LANGKAH 2/3] Dataset sudah ada, melewati download.")
        return
    print("\n[LANGKAH 2/3] Mengunduh dataset dari Hugging Face (tanpa akun)...")
    run_cmd([sys.executable, "download_dataset.py"], "python download_dataset.py")


def step_train():
    if os.path.isfile(os.path.join("model", "bisindo_model.pkl")):
        print("\n[LANGKAH 3/3] Model sudah ada, melewati training.")
        return
    print("\n[LANGKAH 3/3] Melatih model (~2–5 menit)...")
    run_cmd([sys.executable, "train_model.py"], "python train_model.py")


def step_run():
    print("\n[JALANKAN] Memulai aplikasi real-time...")
    run_cmd([sys.executable, "main.py"], "python main.py")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--run-only",   action="store_true",
                        help="Hanya jalankan main.py")
    parser.add_argument("--retrain",    action="store_true",
                        help="Paksa latih ulang model")
    args = parser.parse_args()

    print()
    print("╔══════════════════════════════════════════════════════╗")
    print("║   BISINDO SIGN LANGUAGE TRANSLATOR – SETUP          ║")
    print("║   ✅ Tidak perlu Kaggle / API key apapun            ║")
    print("╚══════════════════════════════════════════════════════╝")

    if args.run_only:
        step_run()
        return

    if args.retrain:
        # Hapus model agar dilatih ulang
        model_path = os.path.join("model", "bisindo_model.pkl")
        if os.path.isfile(model_path):
            os.remove(model_path)
            print("\n[!] Model lama dihapus. Akan dilatih ulang.")

    step_install()
    step_download()
    step_train()
    step_run()


if __name__ == "__main__":
    main()

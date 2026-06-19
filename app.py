import customtkinter as ctk
import tkinter as tk
from tkinter import messagebox
import cv2
from PIL import Image, ImageTk
import numpy as np
import os
import sys
import subprocess
import threading
import queue
import pickle
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score

# Senyapkan pesan error OpenCV yang tidak perlu
os.environ["OPENCV_LOG_LEVEL"] = "SILENT"

# Import fungsi dari utils.py (Tasks API baru)
from utils import mediapipe_detection, draw_styled_landmarks, extract_keypoints

DATA_PATH = os.path.join('dataset')
SEQUENCE_LENGTH = 30

# Konfigurasi Tema Modern
ctk.set_appearance_mode("Dark")
ctk.set_default_color_theme("blue")


class BisindoApp(ctk.CTk):
    def __init__(self):
        super().__init__()

        self.title("BISINDO Translator")
        self.geometry("1200x750")
        self.resizable(True, True)

        self.cap = None
        self.is_camera_running = False
        self.update_frame_id = None
        self.current_mode = "COLLECT"
        self.selected_camera_index = 0

        # State: Collect Data
        self.is_recording = False
        self.record_frames_left = 0
        self.sequence_data = []
        self.current_label_name = ""

        # State: Translate
        self.model = None
        self.actions = []
        self.sequence = []
        self.sentence = []
        self.predictions = []

        # Placeholder kamera (akan dideteksi setelah UI siap)
        self.available_cameras = [0]
        
        # Thread-safe logging queue
        self.log_queue = queue.Queue()

        self.setup_ui()
        
        # Mulai proses queue logging
        self.after(100, self._process_log_queue)

        # Tampilkan menu pertama saat startup
        self.current_frame = None
        self.show_collect_data()

        # Deteksi kamera secara async setelah UI muncul (agar window tidak freeze)
        self.after(500, self._async_detect_cameras)


    def _process_log_queue(self):
        """Memeriksa queue log secara periodik dan menulis ke UI jika aman."""
        try:
            while True:
                message = self.log_queue.get_nowait()
                if hasattr(self, 'log_text') and self.log_text.winfo_exists():
                    self.log_text.insert(tk.END, message + "\n")
                    self.log_text.see(tk.END)
        except queue.Empty:
            pass
        finally:
            if self.winfo_exists():
                self.after(100, self._process_log_queue)

    def _async_detect_cameras(self):
        """Jalankan deteksi kamera di background thread agar UI tidak freeze."""
        def detect():
            cameras = self._detect_cameras()
            # Update UI di main thread
            self.after(0, lambda: self._update_camera_dropdown(cameras))

        threading.Thread(target=detect, daemon=True).start()

    def _update_camera_dropdown(self, cameras):
        """Perbarui dropdown kamera setelah deteksi selesai."""
        self.available_cameras = cameras
        cam_names = self._get_camera_names()

        cam_options = []
        for i in cameras:
            name = cam_names.get(i, f"Kamera {i}")
            # Tandai kamera iPhone dengan emoji
            if 'iphone' in name.lower() or 'continuity' in name.lower():
                label = f"📱 {name} (index {i})"
            elif 'facetime' in name.lower() or 'built' in name.lower():
                label = f"💻 {name} (index {i})"
            else:
                label = f"📷 {name} (index {i})"
            cam_options.append(label)

        if not cam_options:
            cam_options = [f"📷 Kamera {i} (index {i})" for i in cameras]

        self.camera_dropdown.configure(values=cam_options)
        # Set kamera pertama (index terkecil = biasanya laptop built-in)
        self.camera_var.set(cam_options[0])
        self.selected_camera_index = cameras[0]

    def _get_camera_names(self):
        """Ambil nama kamera dari sistem macOS menggunakan system_profiler."""
        names = {}
        try:
            result = subprocess.run(
                ['system_profiler', 'SPCameraDataType'],
                capture_output=True, text=True, timeout=5
            )
            lines = result.stdout.splitlines()
            current_name = None
            idx = 0
            for line in lines:
                line = line.strip()
                if line and ':' not in line and line not in ('Camera:', 'Cameras:'):
                    current_name = line
                    names[idx] = current_name
                    idx += 1
        except Exception:
            pass
        return names

    def _detect_cameras(self):
        """Cek kamera menggunakan backend AVFoundation (native macOS)."""
        cameras = []
        # Redirect stderr untuk senyapkan error OpenCV saat scan
        devnull = open(os.devnull, 'w')
        old_stderr = sys.stderr
        sys.stderr = devnull

        try:
            for i in range(6):
                # Buka kamera tanpa backend eksplisit
                cap = cv2.VideoCapture(i)
                if cap.isOpened():
                    ret, frame = cap.read()
                    if ret and frame is not None:
                        cameras.append(i)
                    cap.release()
        finally:
            sys.stderr = old_stderr
            devnull.close()

        if not cameras:
            cameras = [0]  # Fallback ke index 0
        return cameras


    def setup_ui(self):
        # Sidebar
        self.sidebar = ctk.CTkFrame(self, width=210, corner_radius=0, fg_color="#1a1f2e")
        self.sidebar.pack(side='left', fill='y')
        self.sidebar.pack_propagate(False)

        # Konten utama
        self.content = ctk.CTkFrame(self, corner_radius=0, fg_color="#12151f")
        self.content.pack(side='right', fill='both', expand=True)

        # --- Logo / Judul Sidebar ---
        logo_frame = ctk.CTkFrame(self.sidebar, fg_color="transparent")
        logo_frame.pack(fill='x', pady=(30, 20), padx=20)

        ctk.CTkLabel(logo_frame, text="🤟", font=ctk.CTkFont(size=42)).pack()
        ctk.CTkLabel(logo_frame, text="BISINDO", font=ctk.CTkFont(size=22, weight="bold"), text_color="#5dade2").pack()
        ctk.CTkLabel(logo_frame, text="AI Translator", font=ctk.CTkFont(size=12), text_color="#7f8c8d").pack()

        # Separator
        ctk.CTkFrame(self.sidebar, height=2, fg_color="#2c3e50").pack(fill='x', padx=15, pady=(10, 20))

        # Tombol Navigasi
        nav_label = ctk.CTkLabel(self.sidebar, text="MENU NAVIGASI", font=ctk.CTkFont(size=10, weight="bold"),
                                 text_color="#7f8c8d")
        nav_label.pack(anchor='w', padx=20, pady=(0, 10))

        self.btn_menu1 = ctk.CTkButton(
            self.sidebar, text="  📹  Kumpulkan Data", anchor='w',
            command=self.show_collect_data,
            height=45, corner_radius=10,
            fg_color="#2c3e50", hover_color="#3d5166",
            font=ctk.CTkFont(size=13)
        )
        self.btn_menu1.pack(fill='x', padx=15, pady=5)

        self.btn_menu2 = ctk.CTkButton(
            self.sidebar, text="  🧠  Latih Model", anchor='w',
            command=self.show_train_model,
            height=45, corner_radius=10,
            fg_color="#2c3e50", hover_color="#3d5166",
            font=ctk.CTkFont(size=13)
        )
        self.btn_menu2.pack(fill='x', padx=15, pady=5)

        self.btn_menu3 = ctk.CTkButton(
            self.sidebar, text="  🌐  Terjemahkan", anchor='w',
            command=self.show_translate,
            height=45, corner_radius=10,
            fg_color="#2c3e50", hover_color="#3d5166",
            font=ctk.CTkFont(size=13)
        )
        self.btn_menu3.pack(fill='x', padx=15, pady=5)

        # --- Pemilih Kamera ---
        ctk.CTkFrame(self.sidebar, height=2, fg_color="#2c3e50").pack(fill='x', padx=15, pady=(20, 15))

        cam_label = ctk.CTkLabel(self.sidebar, text="📷  PILIH KAMERA",
                                 font=ctk.CTkFont(size=10, weight="bold"), text_color="#7f8c8d")
        cam_label.pack(anchor='w', padx=20, pady=(0, 8))

        # Buat label yang mudah dibaca untuk setiap kamera
        cam_options = [f"Kamera {i} (index {i})" for i in self.available_cameras]
        if not cam_options:
            cam_options = ["Kamera 0 (index 0)"]

        self.camera_var = tk.StringVar(value=cam_options[0])
        self.camera_dropdown = ctk.CTkOptionMenu(
            self.sidebar,
            values=cam_options,
            variable=self.camera_var,
            command=self._on_camera_change,
            height=36, corner_radius=8,
            fg_color="#2c3e50", button_color="#1a6fa8",
            font=ctk.CTkFont(size=12)
        )
        self.camera_dropdown.pack(fill='x', padx=15, pady=(0, 8))

        self.btn_refresh_cam = ctk.CTkButton(
            self.sidebar, text="🔄 Deteksi Ulang",
            command=self._refresh_cameras,
            height=32, corner_radius=8,
            fg_color="#2d4a3e", hover_color="#27ae60",
            font=ctk.CTkFont(size=11)
        )
        self.btn_refresh_cam.pack(fill='x', padx=15)

        # Footer Sidebar
        ctk.CTkLabel(self.sidebar, text="MediaPipe × scikit-learn",
                     font=ctk.CTkFont(size=10), text_color="#4a5568").pack(side='bottom', pady=20)

    def _set_active_button(self, active_btn):
        for btn in [self.btn_menu1, self.btn_menu2, self.btn_menu3]:
            btn.configure(fg_color="#2c3e50")
        active_btn.configure(fg_color="#1a6fa8")

    def stop_camera(self):
        self.is_camera_running = False
        if getattr(self, 'update_frame_id', None) is not None:
            self.after_cancel(self.update_frame_id)
            self.update_frame_id = None

        if self.cap:
            self.cap.release()
            self.cap = None

    def _on_camera_change(self, selection):
        """Dipanggil saat user memilih kamera lain dari dropdown."""
        # Format label: "💻 FaceTime HD Camera (index 0)" -> ambil angka sebelum ')'
        try:
            self.selected_camera_index = int(selection.split("index ")[1].rstrip(")"))
        except (IndexError, ValueError):
            self.selected_camera_index = 0

        # Restart kamera jika sedang aktif secara asynchronous agar tidak freeze
        if self.is_camera_running:
            self.stop_camera()
            
            def restart():
                # Jalankan start_camera di thread aman
                self.after(0, self.start_camera)
                
            # Beri jeda sedikit agar rilis kamera sebelumnya selesai
            threading.Timer(0.5, restart).start()

    def _refresh_cameras(self):
        """Deteksi ulang kamera yang tersedia dan perbarui dropdown."""
        self.btn_refresh_cam.configure(text="⏳ Mendeteksi...", state='disabled')
        self.update()

        def do_refresh():
            cameras = self._detect_cameras()
            def finish():
                self._update_camera_dropdown(cameras)
                self.btn_refresh_cam.configure(text="🔄 Deteksi Ulang", state='normal')
                info = "\n".join([f"  • Kamera index {i}" for i in cameras])
                messagebox.showinfo(
                    "Kamera Ditemukan",
                    f"Ditemukan {len(cameras)} kamera:\n{info}\n\nPilih kamera yang sesuai dari dropdown."
                )
            self.after(0, finish)

        threading.Thread(target=do_refresh, daemon=True).start()

    def start_camera(self):
        if not self.is_camera_running:
            # Buka kamera tanpa menspesifikkan backend karena bisa menyebabkan error dengan index
            self.cap = cv2.VideoCapture(self.selected_camera_index)
            if not self.cap.isOpened():
                messagebox.showerror(
                    "Akses Kamera Ditolak",
                    f"Tidak dapat membuka Kamera index {self.selected_camera_index}.\n\n"
                    "Coba:\n"
                    "1. Pilih kamera lain dari dropdown di sidebar\n"
                    "2. Tekan tombol '🔄 Deteksi Ulang'\n"
                    "3. Beri izin kamera: System Settings → Privacy & Security → Camera"
                )
                return
            self.cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
            self.cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
            self.is_camera_running = True
            self.update_frame()

    def clear_content(self):
        if self.current_frame:
            self.current_frame.destroy()
        self.current_frame = ctk.CTkFrame(self.content, fg_color="transparent")
        self.current_frame.pack(fill='both', expand=True)

    # ==============================
    # MENU 1: COLLECT DATA
    # ==============================
    def show_collect_data(self):
        self.stop_camera()
        self.clear_content()
        self.current_mode = "COLLECT"
        self._set_active_button(self.btn_menu1)

        # Header
        header = ctk.CTkFrame(self.current_frame, fg_color="#1e2535", corner_radius=0, height=65)
        header.pack(fill='x')
        header.pack_propagate(False)
        ctk.CTkLabel(header, text="📹  Kumpulkan Data Gestur",
                     font=ctk.CTkFont(size=18, weight="bold")).pack(side='left', padx=25, pady=15)

        # Panel Kontrol
        ctrl = ctk.CTkFrame(self.current_frame, fg_color="#1a1f2e", corner_radius=12)
        ctrl.pack(fill='x', padx=20, pady=15, ipady=12)

        ctk.CTkLabel(ctrl, text="Label (Huruf/Kata):", font=ctk.CTkFont(size=13)).pack(side='left', padx=(20, 8))
        self.entry_label = ctk.CTkEntry(ctrl, placeholder_text='Contoh: A atau Halo', width=160,
                                        height=36, corner_radius=8)
        self.entry_label.pack(side='left', padx=(0, 15))

        self.btn_record = ctk.CTkButton(
            ctrl, text="⏺  Rekam Gestur", command=self.start_recording,
            fg_color="#27ae60", hover_color="#1e8449",
            height=36, corner_radius=8, font=ctk.CTkFont(size=13, weight="bold")
        )
        self.btn_record.pack(side='left', padx=5)

        self.lbl_status = ctk.CTkLabel(ctrl, text="● Standby",
                                       text_color="#f39c12", font=ctk.CTkFont(size=13, weight="bold"))
        self.lbl_status.pack(side='left', padx=20)

        self.lbl_count = ctk.CTkLabel(ctrl, text="Total Data: 0",
                                      text_color="#7f8c8d", font=ctk.CTkFont(size=12))
        self.lbl_count.pack(side='right', padx=20)

        # Area Kamera
        cam_outer = ctk.CTkFrame(self.current_frame, fg_color="#0d1117", corner_radius=12)
        cam_outer.pack(fill='both', expand=True, padx=20, pady=(0, 20))

        self.video_label = tk.Label(cam_outer, bg='#0d1117')
        self.video_label.pack(expand=True, fill='both', padx=4, pady=4)

        self.start_camera()

    def start_recording(self):
        label_name = self.entry_label.get().strip()
        if not label_name:
            messagebox.showwarning("Peringatan", "Isi nama label terlebih dahulu!")
            return

        os.makedirs(os.path.join(DATA_PATH, label_name), exist_ok=True)
        self.current_label_name = label_name
        self.record_frames_left = SEQUENCE_LENGTH
        self.sequence_data = []
        self.is_recording = True
        self.lbl_status.configure(text="● MEREKAM...", text_color="#e74c3c")
        self.btn_record.configure(state='disabled')

    # ==============================
    # MENU 2: TRAIN MODEL
    # ==============================
    def show_train_model(self):
        self.stop_camera()
        self.clear_content()
        self.current_mode = "TRAIN"
        self._set_active_button(self.btn_menu2)

        # Header
        header = ctk.CTkFrame(self.current_frame, fg_color="#1e2535", corner_radius=0, height=65)
        header.pack(fill='x')
        header.pack_propagate(False)
        ctk.CTkLabel(header, text="🧠  Latih Model AI",
                     font=ctk.CTkFont(size=18, weight="bold")).pack(side='left', padx=25, pady=15)

        # Main panel
        main = ctk.CTkFrame(self.current_frame, fg_color="transparent")
        main.pack(fill='both', expand=True, padx=20, pady=20)

        info_frame = ctk.CTkFrame(main, fg_color="#1a1f2e", corner_radius=12)
        info_frame.pack(fill='x', pady=(0, 20), ipady=15)

        ctk.CTkLabel(info_frame, text="Algoritma: Random Forest Classifier",
                     font=ctk.CTkFont(size=14), text_color="#5dade2").pack(pady=(10, 4))
        ctk.CTkLabel(info_frame, text="Sistem akan memproses semua data gestur di folder 'dataset' dan membuat model AI.",
                     font=ctk.CTkFont(size=12), text_color="#95a5a6").pack(pady=(0, 10))

        self.btn_train = ctk.CTkButton(
            main, text="🚀  MULAI TRAINING SEKARANG",
            command=self.run_training_thread,
            height=55, corner_radius=10,
            fg_color="#1a6fa8", hover_color="#2980b9",
            font=ctk.CTkFont(size=16, weight="bold")
        )
        self.btn_train.pack(pady=(0, 20))

        log_label = ctk.CTkLabel(main, text="LOG OUTPUT:", font=ctk.CTkFont(size=11, weight="bold"),
                                 text_color="#7f8c8d")
        log_label.pack(anchor='w', pady=(0, 5))

        self.log_text = ctk.CTkTextbox(
            main, font=ctk.CTkFont(family="Menlo", size=12),
            fg_color="#0d1117", corner_radius=10,
            text_color="#00ff9d"
        )
        self.log_text.pack(fill='both', expand=True)
        self.log(">>> Sistem siap. Tekan 'MULAI TRAINING SEKARANG' untuk memproses dataset.\n")

    def log(self, message):
        """Kirim pesan ke queue agar ditulis secara thread-safe."""
        self.log_queue.put(message)

    def _safe_ui(self, fn):
        """Jalankan fn di main thread hanya jika window masih ada."""
        def wrapper():
            try:
                if self.winfo_exists():
                    fn()
            except Exception:
                pass
        self.after(0, wrapper)

    def run_training_thread(self):
        if getattr(self, 'is_training', False):
            messagebox.showwarning("Training Berjalan", "Proses training sedang berlangsung, harap tunggu.")
            return
        self.is_training = True
        self.btn_train.configure(state='disabled', text="⏳  Training sedang berjalan...")
        threading.Thread(target=self.train_process, daemon=True).start()

    def train_process(self):
        try:
            self.log("=" * 50)
            self.log("Memulai proses training...")
            if not os.path.exists(DATA_PATH):
                self.log("[ERROR] Folder 'dataset' tidak ditemukan. Rekam data terlebih dahulu.")
                return

            actions = np.array([f.name for f in os.scandir(DATA_PATH) if f.is_dir()])
            if len(actions) == 0:
                self.log("[ERROR] Dataset kosong!")
                return

            self.log(f"[INFO] Ditemukan {len(actions)} kelas: {list(actions)}")
            label_map = {label: num for num, label in enumerate(actions)}

            sequences, labels = [], []
            for action in actions:
                action_path = os.path.join(DATA_PATH, action)
                count = 0
                for fname in os.listdir(action_path):
                    if fname.endswith('.npy'):
                        data = np.load(os.path.join(action_path, fname))
                        if data.shape == (SEQUENCE_LENGTH, 126):
                            sequences.append(data.flatten())
                            labels.append(label_map[action])
                            count += 1
                self.log(f"  → '{action}': {count} sequence")

            if len(sequences) < 2:
                self.log("[ERROR] Terlalu sedikit data. Tambahkan lebih banyak rekaman.")
                return

            X, y = np.array(sequences), np.array(labels)
            X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.15, random_state=42)

            self.log(f"\n[INFO] Training dengan {len(X_train)} sampel, validasi {len(X_test)} sampel...")
            # PENTING: Gunakan n_jobs=None (single core) agar tidak menyebabkan freeze saat prediksi real-time
            model = RandomForestClassifier(n_estimators=150, random_state=42, n_jobs=None)
            model.fit(X_train, y_train)

            acc = accuracy_score(y_test, model.predict(X_test)) * 100
            self.log(f"[HASIL] Akurasi Validasi: {acc:.2f}%")

            with open('action_model.pkl', 'wb') as f:
                pickle.dump(model, f)
            np.save('actions.npy', actions)

            self.log("\n[✓] Model berhasil disimpan: action_model.pkl")
            self.log("=" * 50)

            # Tampilkan popup selesai jika masih di menu training
            def on_done():
                try:
                    if self.winfo_exists():
                        messagebox.showinfo(
                            "Training Selesai! ✅",
                            f"Model berhasil dilatih!\nAkurasi: {acc:.2f}%\n\nSilakan buka menu Terjemahkan."
                        )
                except Exception:
                    pass
            self.after(0, on_done)

        except Exception as e:
            self.log(f"[ERROR] {e}")
        finally:
            self.is_training = False
            # Reset tombol hanya jika masih di halaman training
            def reset_btn():
                try:
                    if hasattr(self, 'btn_train') and self.btn_train.winfo_exists():
                        self.btn_train.configure(state='normal', text="🚀  MULAI TRAINING SEKARANG")
                except Exception:
                    pass
            self.after(0, reset_btn)

    # ==============================
    # MENU 3: TRANSLATE
    # ==============================
    def show_translate(self):
        self.stop_camera()
        self.clear_content()
        self.current_mode = "TRANSLATE"
        self._set_active_button(self.btn_menu3)

        # Header
        header = ctk.CTkFrame(self.current_frame, fg_color="#1e2535", corner_radius=0, height=65)
        header.pack(fill='x')
        header.pack_propagate(False)
        ctk.CTkLabel(header, text="🌐  Penerjemah Real-time",
                     font=ctk.CTkFont(size=18, weight="bold")).pack(side='left', padx=25, pady=15)

        if not os.path.exists('action_model.pkl') or not os.path.exists('actions.npy'):
            err = ctk.CTkFrame(self.current_frame, fg_color="transparent")
            err.pack(expand=True)
            ctk.CTkLabel(err, text="⚠️",  font=ctk.CTkFont(size=60)).pack(pady=20)
            ctk.CTkLabel(err, text="Model Belum Dilatih",
                         font=ctk.CTkFont(size=24, weight="bold"), text_color="#e74c3c").pack()
            ctk.CTkLabel(err, text="Silakan kumpulkan data dan latih model terlebih dahulu.",
                         font=ctk.CTkFont(size=14), text_color="#95a5a6").pack(pady=10)
            ctk.CTkButton(err, text="Pergi ke Latih Model →", command=self.show_train_model,
                          height=40).pack(pady=20)
            return

        with open('action_model.pkl', 'rb') as f:
            self.model = pickle.load(f)
            # Sangat penting: matikan n_jobs (multiprocessing) saat memprediksi 1 frame,
            # karena ini membuat CPU overhead sangat besar di macOS dan menyebabkan UI freeze.
            if hasattr(self.model, 'n_jobs'):
                self.model.n_jobs = None
        
        self.actions = np.load('actions.npy', allow_pickle=True)
        self.sequence, self.sentence, self.predictions = [], [], []

        # Panel Hasil Terjemahan
        result_frame = ctk.CTkFrame(self.current_frame, fg_color="#1a1f2e", corner_radius=12)
        result_frame.pack(fill='x', padx=20, pady=15, ipady=12)

        ctk.CTkLabel(result_frame, text="Hasil Terjemahan:",
                     font=ctk.CTkFont(size=13), text_color="#7f8c8d").pack(side='left', padx=20)

        self.lbl_sentence = ctk.CTkLabel(
            result_frame, text="...",
            font=ctk.CTkFont(size=30, weight="bold"), text_color="#2ecc71"
        )
        self.lbl_sentence.pack(side='left', padx=10)

        self.lbl_predict = ctk.CTkLabel(result_frame, text="",
                                        font=ctk.CTkFont(size=13), text_color="#f39c12")
        self.lbl_predict.pack(side='left', padx=10)

        ctk.CTkButton(result_frame, text="🗑 Hapus", command=self.clear_sentence,
                      fg_color="#c0392b", hover_color="#e74c3c",
                      width=90, height=36, corner_radius=8).pack(side='right', padx=20)

        # Area Kamera
        cam_outer = ctk.CTkFrame(self.current_frame, fg_color="#0d1117", corner_radius=12)
        cam_outer.pack(fill='both', expand=True, padx=20, pady=(0, 20))

        self.video_label = tk.Label(cam_outer, bg='#0d1117')
        self.video_label.pack(expand=True, fill='both', padx=4, pady=4)

        self.start_camera()

    def clear_sentence(self):
        self.sentence = []
        self.predictions = []
        self.lbl_sentence.configure(text="...")

    # ==============================
    # CAMERA LOOP
    # ==============================
    def update_frame(self):
        if not self.is_camera_running or self.cap is None:
            return

        ret, frame = self.cap.read()
        if not ret:
            self.after(15, self.update_frame)
            return

        frame = cv2.flip(frame, 1)
        image, results = mediapipe_detection(frame)
        draw_styled_landmarks(image, results)

        # ---- Mode: Collect ----
        if self.current_mode == "COLLECT":
            if self.is_recording:
                progress = SEQUENCE_LENGTH - self.record_frames_left + 1
                pct = int((progress / SEQUENCE_LENGTH) * 100)

                # Overlay rekaman
                overlay = image.copy()
                cv2.rectangle(overlay, (10, 10), (300, 65), (0, 0, 0), -1)
                cv2.addWeighted(overlay, 0.6, image, 0.4, 0, image)
                cv2.putText(image, f"MEREKAM {progress}/{SEQUENCE_LENGTH}",
                            (20, 50), cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 80, 255), 2)

                keypoints = extract_keypoints(results)
                self.sequence_data.append(keypoints)
                self.record_frames_left -= 1

                if self.record_frames_left <= 0:
                    self.is_recording = False
                    path = os.path.join(DATA_PATH, self.current_label_name)
                    count = len([f for f in os.listdir(path) if f.endswith('.npy')])
                    np.save(os.path.join(path, f"{count}.npy"), self.sequence_data)

                    self.lbl_status.configure(text=f"● Tersimpan! #{count + 1}", text_color="#2ecc71")
                    self.btn_record.configure(state='normal')

                    all_data = sum(
                        len([f for f in os.listdir(os.path.join(DATA_PATH, d)) if f.endswith('.npy')])
                        for d in os.listdir(DATA_PATH)
                        if os.path.isdir(os.path.join(DATA_PATH, d))
                    )
                    self.lbl_count.configure(text=f"Total Data: {all_data}")

        # ---- Mode: Translate ----
        elif self.current_mode == "TRANSLATE":
            keypoints = extract_keypoints(results)
            self.sequence.append(keypoints)
            self.sequence = self.sequence[-SEQUENCE_LENGTH:]

            if len(self.sequence) == SEQUENCE_LENGTH:
                flat = np.array(self.sequence).flatten()
                proba = self.model.predict_proba([flat])[0]
                pred_idx = np.argmax(proba)
                confidence = proba[pred_idx]
                predicted_word = self.actions[pred_idx]

                self.predictions.append(pred_idx)
                self.predictions = self.predictions[-30:]

                # Tampilkan prediksi saat ini di overlay
                conf_pct = int(confidence * 100)
                cv2.putText(image, f"{predicted_word} ({conf_pct}%)",
                            (20, 50), cv2.FONT_HERSHEY_SIMPLEX, 1.2, (0, 255, 100), 2)

                if len(self.predictions) >= 15 and len(np.unique(self.predictions[-15:])) == 1:
                    if confidence > 0.60:
                        if not self.sentence or self.sentence[-1] != predicted_word:
                            self.sentence.append(predicted_word)

                if len(self.sentence) > 8:
                    self.sentence = self.sentence[-8:]

                self.lbl_sentence.configure(text=" ".join(self.sentence) if self.sentence else "...")
                self.lbl_predict.configure(text=f"({predicted_word}: {conf_pct}%)")

        # Render frame ke GUI
        img_rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
        pil_img = Image.fromarray(img_rgb)

        # Resize agar pas dengan frame
        label_w = self.video_label.winfo_width()
        label_h = self.video_label.winfo_height()
        if label_w > 10 and label_h > 10:
            pil_img = pil_img.resize((label_w, label_h), Image.LANCZOS)

        imgtk = ImageTk.PhotoImage(image=pil_img)
        self.video_label.imgtk = imgtk
        self.video_label.configure(image=imgtk)

        self.update_frame_id = self.after(15, self.update_frame)


if __name__ == '__main__':
    app = BisindoApp()
    app.protocol("WM_DELETE_WINDOW", lambda: (app.stop_camera(), app.destroy()))
    app.mainloop()

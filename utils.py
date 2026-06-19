import cv2
import numpy as np
import mediapipe as mp
from mediapipe.tasks import python as mp_python
from mediapipe.tasks.python import vision as mp_vision
import os

MODEL_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'hand_landmarker.task')

# Inisialisasi Hand Landmarker menggunakan Tasks API
_base_options = mp_python.BaseOptions(model_asset_path=MODEL_PATH)
_options = mp_vision.HandLandmarkerOptions(
    base_options=_base_options,
    running_mode=mp_vision.RunningMode.IMAGE,
    num_hands=2,
    min_hand_detection_confidence=0.5,
    min_hand_presence_confidence=0.5,
    min_tracking_confidence=0.5,
)
hand_landmarker = mp_vision.HandLandmarker.create_from_options(_options)

# Koneksi antar titik tangan (untuk menggambar)
HAND_CONNECTIONS = [
    (0, 1), (1, 2), (2, 3), (3, 4),
    (0, 5), (5, 6), (6, 7), (7, 8),
    (0, 9), (9, 10), (10, 11), (11, 12),
    (0, 13), (13, 14), (14, 15), (15, 16),
    (0, 17), (17, 18), (18, 19), (19, 20),
    (5, 9), (9, 13), (13, 17), (5, 17),
]


def mediapipe_detection(frame_bgr):
    """
    Mendeteksi landmark tangan dari frame BGR OpenCV.
    Mengembalikan frame asli dan hasil deteksi.
    """
    frame_rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
    mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=frame_rgb)
    results = hand_landmarker.detect(mp_image)
    return frame_bgr, results


def draw_styled_landmarks(image, results):
    """
    Menggambar landmark dan koneksi tangan di atas frame BGR menggunakan OpenCV.
    """
    if not results.hand_landmarks:
        return

    h, w, _ = image.shape
    colors = [(0, 220, 90), (90, 100, 255)]  # Hijau untuk tangan 1, Biru-ungu untuk tangan 2

    for idx, hand_landmarks in enumerate(results.hand_landmarks):
        color = colors[idx % len(colors)]
        points = {}

        for i, lm in enumerate(hand_landmarks):
            cx, cy = int(lm.x * w), int(lm.y * h)
            points[i] = (cx, cy)
            cv2.circle(image, (cx, cy), 5, color, -1)
            cv2.circle(image, (cx, cy), 7, (255, 255, 255), 1)

        for start, end in HAND_CONNECTIONS:
            if start in points and end in points:
                cv2.line(image, points[start], points[end], color, 2)


def extract_keypoints(results):
    """
    Mengekstrak koordinat x, y, z dari kedua tangan.
    Output: array flat 126 nilai (2 tangan x 21 titik x 3 koordinat).
    Jika tangan tidak terdeteksi, diisi nol.
    """
    lh = np.zeros(21 * 3)
    rh = np.zeros(21 * 3)

    if results.hand_landmarks and results.handedness:
        for i, hand_landmarks in enumerate(results.hand_landmarks):
            label = results.handedness[i][0].category_name  # "Left" atau "Right"
            keypoints = np.array([[lm.x, lm.y, lm.z] for lm in hand_landmarks]).flatten()
            if label == "Left":
                lh = keypoints
            else:
                rh = keypoints

    return np.concatenate([lh, rh])

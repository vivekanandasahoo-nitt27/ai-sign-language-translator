import numpy as np
import mediapipe as mp
import tensorflow as tf
import joblib
import json
from collections import deque
import cv2

# ================= LOAD =================
MODEL_PATH = "modelnet_model.h5"
SCALER_PATH = "scaler.pkl"
LABELS_PATH = "labels1.json"

model = tf.keras.models.load_model(MODEL_PATH)
scaler = joblib.load(SCALER_PATH)

with open(LABELS_PATH, "r") as f:
    LABELS = json.load(f)

# ================= MEDIAPIPE =================
mp_hands = mp.solutions.hands
hands = mp_hands.Hands(
    static_image_mode=False,
    max_num_hands=2,
    min_detection_confidence=0.6
)

# ================= BUFFER =================
buffer = deque(maxlen=10)
stable_label = ""

# ================= YOUR SAME FUNCTION =================
def extract_features(frame):
    image_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    result = hands.process(image_rgb)

    if not result.multi_hand_landmarks:
        return None, result

    all_landmarks = []

    for hand in result.multi_hand_landmarks[:2]:
        landmarks = []
        for lm in hand.landmark:
            landmarks.append([lm.x, lm.y, lm.z])

        landmarks = np.array(landmarks)

        wrist = landmarks[0]
        landmarks = landmarks - wrist

        max_dist = np.max(np.linalg.norm(landmarks, axis=1))
        landmarks = landmarks / (max_dist + 1e-6)

        all_landmarks.append(landmarks.flatten())

    if len(all_landmarks) == 1:
        all_landmarks.append(np.zeros(63))

    features = np.concatenate(all_landmarks).reshape(1, -1)
    features = scaler.transform(features)

    return features, result

# ================= PREDICT =================
def predict_letter(frame):
    global stable_label

    features, result = extract_features(frame)

    if features is None:
        return "", 0

    preds = model.predict(features, verbose=0)

    class_id = np.argmax(preds)
    confidence = np.max(preds)

    label = LABELS[class_id]

    # smoothing (same as your logic)
    buffer.append(label)

    if buffer.count(label) > 6 and confidence > 0.7:
        stable_label = label

    return stable_label, confidence
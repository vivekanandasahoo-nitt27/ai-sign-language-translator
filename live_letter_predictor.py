import cv2
import numpy as np
import mediapipe as mp
import tensorflow as tf
import joblib
import json

# ================= LOAD MODEL =================
MODEL_PATH = "modelnet_model.h5"
SCALER_PATH = "scaler.pkl"
LABELS_PATH = "labels1.json"

print("📌 Loading model...")
model = tf.keras.models.load_model(MODEL_PATH)

print("📌 Loading scaler...")
scaler = joblib.load(SCALER_PATH)

print("📌 Loading labels...")
with open(LABELS_PATH, "r") as f:
    LABELS = json.load(f)

# ================= MEDIAPIPE =================
mp_hands = mp.solutions.hands
hands = mp_hands.Hands(
    static_image_mode=False,
    max_num_hands=2,
    min_detection_confidence=0.6
)

mp_draw = mp.solutions.drawing_utils

# ================= FEATURE EXTRACTION =================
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

        # normalize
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

# ================= MAIN =================
cap = cv2.VideoCapture(0)

print("🎥 Starting camera... Press 'q' to quit")

while True:
    ret, frame = cap.read()
    if not ret:
        break

    frame = cv2.flip(frame, 1)

    features, result = extract_features(frame)

    label = ""
    confidence = 0

    if features is not None:
        preds = model.predict(features, verbose=0)

        class_id = np.argmax(preds)
        confidence = np.max(preds)

        label = LABELS[class_id]

    # draw landmarks
    if result.multi_hand_landmarks:
        for hand_landmarks in result.multi_hand_landmarks:
            mp_draw.draw_landmarks(frame, hand_landmarks, mp_hands.HAND_CONNECTIONS)

    # display prediction
    cv2.putText(frame, f"Letter: {label}", (10, 40),
                cv2.FONT_HERSHEY_SIMPLEX, 1, (0,255,0), 2)

    cv2.putText(frame, f"Confidence: {confidence:.2f}", (10, 80),
                cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255,255,255), 2)

    cv2.imshow("Live Letter Prediction", frame)

    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()
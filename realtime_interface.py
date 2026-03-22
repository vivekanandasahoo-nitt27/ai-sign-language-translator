import cv2
import numpy as np
import mediapipe as mp
import json
from collections import deque
from tensorflow.keras.models import load_model

# ================= LOAD MODEL =================
model = load_model("best_model.h5")

with open("labels.json") as f:
    label_map = json.load(f)

inv_map = {v: k for k, v in label_map.items()}

print("✅ Model Loaded")

# ================= MEDIAPIPE =================
mp_hands = mp.solutions.hands
mp_pose = mp.solutions.pose
mp_draw = mp.solutions.drawing_utils

hands = mp_hands.Hands(
    static_image_mode=False,
    max_num_hands=2,
    min_detection_confidence=0.5
)

pose = mp_pose.Pose(
    static_image_mode=False,
    min_detection_confidence=0.5
)

# ================= BUFFER =================
buffer = deque(maxlen=15)  # last 15 frames
current_word = ""

# ================= WEBCAM =================
cap = cv2.VideoCapture(0)

print("🎥 Starting camera... Press 'q' to exit")

while True:
    ret, frame = cap.read()
    if not ret:
        break

    frame = cv2.flip(frame, 1)
    image = cv2.resize(frame, (224, 224))
    image_rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)

    # ================= HANDS =================
    result_hands = hands.process(image_rgb)
    hand_points = []

    if result_hands.multi_hand_landmarks:
        for hand in result_hands.multi_hand_landmarks[:2]:
            for lm in hand.landmark:
                hand_points.append([lm.x, lm.y, lm.z])

            # draw hand
            mp_draw.draw_landmarks(frame, hand, mp_hands.HAND_CONNECTIONS)

    while len(hand_points) < 42:
        hand_points.append([0, 0, 0])

    hand_points = np.array(hand_points)

    # ================= POSE =================
    result_pose = pose.process(image_rgb)

    if result_pose.pose_landmarks:
        idxs = [11,12,13,14,15,16]
        pose_points = np.array([
            [result_pose.pose_landmarks.landmark[i].x,
             result_pose.pose_landmarks.landmark[i].y,
             result_pose.pose_landmarks.landmark[i].z]
            for i in idxs
        ])

        left_sh, right_sh = pose_points[0], pose_points[1]
        center = (left_sh + right_sh) / 2
        scale = np.linalg.norm(left_sh - right_sh)

        if scale < 1e-4:
            scale = 1.0

        pose_flag = 1

        # draw pose
        mp_draw.draw_landmarks(frame, result_pose.pose_landmarks, mp_pose.POSE_CONNECTIONS)

    else:
        pose_points = np.zeros((6,3))
        center = hand_points[0]
        scale = np.linalg.norm(hand_points[0] - hand_points[9])

        if scale < 1e-4:
            scale = 1.0

        pose_flag = 0

    # ================= FEATURES =================
    all_points = np.vstack([hand_points, pose_points])
    all_points = (all_points - center) / scale
    features = all_points.flatten()
    features = np.append(features, pose_flag)

    features = np.expand_dims(features, axis=0)

    # ================= PREDICTION =================
    pred = model.predict(features, verbose=0)
    pred_class = np.argmax(pred)
    confidence = np.max(pred)

    word = inv_map[pred_class]

    # ================= SMOOTHING =================
    buffer.append(word)

    if buffer.count(word) > 10 and confidence > 0.8:
        current_word = word

    # ================= DISPLAY =================
    h, w, _ = frame.shape

    # Top text
    cv2.putText(frame, f"Word: {current_word}", (10, 40),
                cv2.FONT_HERSHEY_SIMPLEX, 1, (0,255,0), 2)

    cv2.putText(frame, f"Conf: {confidence:.2f}", (10, 80),
                cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255,255,0), 2)

    # Draw box
    cv2.rectangle(frame, (5,5), (w-5, h-5), (0,255,0), 2)

    cv2.imshow("Sign Language Detection", frame)

    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()
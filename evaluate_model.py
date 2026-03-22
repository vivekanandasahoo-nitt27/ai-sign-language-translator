import os
import cv2
import numpy as np
import mediapipe as mp
import json

from tensorflow.keras.models import load_model

from sklearn.metrics import accuracy_score, confusion_matrix



import matplotlib.pyplot as plt
print("The testing started ")

# ================= LOAD =================
model = load_model("final_model.h5")

with open("labels.json") as f:
    label_map = json.load(f)

inv_map = {v: k for k, v in label_map.items()}

# ================= MEDIAPIPE =================
mp_hands = mp.solutions.hands
mp_pose = mp.solutions.pose

hands = mp_hands.Hands(static_image_mode=True, max_num_hands=2)
pose = mp_pose.Pose(static_image_mode=True)

# ================= TEST DATA =================
TEST_DIR = "Dataset_test/Dataset_test"

y_true = []
y_pred = []

IMG_SIZE = 224

# ================= LOOP =================
for img_name in os.listdir(TEST_DIR):

    if not img_name.lower().endswith((".jpg", ".jpeg", ".png")):
        continue

    # 🔥 extract label from filename
    label = img_name.split(".")[0].lower()

    if label not in label_map:
        continue

    img_path = os.path.join(TEST_DIR, img_name)

    image = cv2.imread(img_path)
    if image is None:
        continue

    image = cv2.resize(image, (224, 224))
    image_rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)

    # ===== SAME FEATURE EXTRACTION =====
    result_hands = hands.process(image_rgb)
    hand_points = []

    if result_hands.multi_hand_landmarks:
        for hand in result_hands.multi_hand_landmarks[:2]:
            for lm in hand.landmark:
                hand_points.append([lm.x, lm.y, lm.z])

    while len(hand_points) < 42:
        hand_points.append([0, 0, 0])

    hand_points = np.array(hand_points)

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
    else:
        pose_points = np.zeros((6,3))
        center = hand_points[0]
        scale = np.linalg.norm(hand_points[0] - hand_points[9])

        if scale < 1e-4:
            scale = 1.0

        pose_flag = 0

    all_points = np.vstack([hand_points, pose_points])
    all_points = (all_points - center) / scale
    features = all_points.flatten()
    features = np.append(features, pose_flag)

    features = np.expand_dims(features, axis=0)

    pred = model.predict(features, verbose=0)
    pred_class = np.argmax(pred)

    # ===== STORE =====
    y_true.append(label_map[label])
    y_pred.append(pred_class)
# ================= METRICS =================
acc = accuracy_score(y_true, y_pred)

print("\n🎯 TEST ACCURACY:", acc * 100, "%")

# ================= CONFUSION MATRIX =================
cm = confusion_matrix(y_true, y_pred)

print("\n📊 Confusion Matrix Shape:", cm.shape)

# OPTIONAL: visualize (only for smaller subset)
plt.figure(figsize=(12,10))

plt.title("Confusion Matrix")
plt.xlabel("Predicted")
plt.ylabel("Actual")
plt.show()
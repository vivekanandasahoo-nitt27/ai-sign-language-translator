import os
import cv2
import numpy as np
import mediapipe as mp
import json
from tqdm import tqdm

# ================= CONFIG =================
DATA_DIR = r"D:\DATASET\archive\dataset_aug"
OUTPUT_X = "X.npy"
OUTPUT_Y = "y.npy"
OUTPUT_LABELS = "labels.json"

IMG_SIZE = 224

print("🚀 Feature extraction started...")

# ================= MEDIAPIPE =================
mp_hands = mp.solutions.hands
mp_pose = mp.solutions.pose

hands = mp_hands.Hands(
    static_image_mode=True,
    max_num_hands=2,
    min_detection_confidence=0.5
)

pose = mp_pose.Pose(
    static_image_mode=True,
    model_complexity=1,
    min_detection_confidence=0.5
)

# ================= STORAGE =================
X = []
y = []

labels = sorted([
    d for d in os.listdir(DATA_DIR)
    if os.path.isdir(os.path.join(DATA_DIR, d))
])

label_map = {label: i for i, label in enumerate(labels)}

print(f"📌 Total Classes: {len(labels)}")

processed = 0
skipped = 0

# ================= PROCESS =================
for label in labels:

    class_path = os.path.join(DATA_DIR, label)

    images = [
        img for img in os.listdir(class_path)
        if img.lower().endswith((".jpg", ".jpeg", ".png"))
    ]

    if len(images) == 0:
        print(f"⚠️ Skipping empty class: {label}")
        continue

    print(f"\n📂 Processing: {label} ({len(images)} images)")

    for img_name in images:

        try:
            img_path = os.path.join(class_path, img_name)
            image = cv2.imread(img_path)

            if image is None:
                skipped += 1
                continue

            # Resize for consistency
            image = cv2.resize(image, (IMG_SIZE, IMG_SIZE))
            image_rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)

            # ================= HANDS =================
            try:
                result_hands = hands.process(image_rgb)
            except:
                skipped += 1
                continue
            hand_points = []

            if result_hands.multi_hand_landmarks:
                for hand in result_hands.multi_hand_landmarks[:2]:
                    for lm in hand.landmark:
                        hand_points.append([lm.x, lm.y, lm.z])

            # Pad to fixed size (2 hands)
            while len(hand_points) < 42:
                hand_points.append([0, 0, 0])

            hand_points = np.array(hand_points)  # (42,3)

            # ================= POSE =================
            try:
                result_pose = pose.process(image_rgb)
            except:
                result_pose = None

            pose_flag = 0  # 🔥 important

            if result_pose is not None and result_pose.pose_landmarks:

                idxs = [11, 12, 13, 14, 15, 16]

                pose_points = np.array([
                    [
                        result_pose.pose_landmarks.landmark[i].x,
                        result_pose.pose_landmarks.landmark[i].y,
                        result_pose.pose_landmarks.landmark[i].z
                    ]
                    for i in idxs
                ])

                # ===== MULTI-LEVEL NORMALIZATION =====
                left_sh, right_sh = pose_points[0], pose_points[1]
                left_el, right_el = pose_points[2], pose_points[3]

                # Try shoulder
                scale = np.linalg.norm(left_sh - right_sh)

                if scale > 1e-4:
                    center = (left_sh + right_sh) / 2
                    pose_flag = 1

                else:
                    # fallback → elbow
                    scale = np.linalg.norm(left_el - right_el)

                    if scale > 1e-4:
                        center = (left_el + right_el) / 2
                        pose_flag = 1
                    else:
                        # fallback → hand
                        center = hand_points[0]
                        scale = np.linalg.norm(hand_points[0] - hand_points[9])
                        if scale < 1e-4:
                            scale = 1.0

            else:
                pose_points = np.zeros((6, 3))

                # fallback → hand normalization
                center = hand_points[0]
                scale = np.linalg.norm(hand_points[0] - hand_points[9])
                if scale < 1e-4:
                    scale = 1.0

            # ================= COMBINE =================
            all_points = np.vstack([hand_points, pose_points])

            # ================= NORMALIZE =================
            all_points = (all_points - center) / scale

            # ================= FLATTEN =================
            features = all_points.flatten()

            # 🔥 ADD POSE FLAG
            features = np.append(features, pose_flag)

            X.append(features)
            y.append(label_map[label])

            processed += 1

        except Exception as e:
            skipped += 1
            continue

# ================= SAVE =================
X = np.array(X, dtype=np.float32)
y = np.array(y, dtype=np.int32)

print("\n📊 SUMMARY")
print(f"✔ Processed: {processed}")
print(f"❌ Skipped: {skipped}")

if len(X) == 0:
    print("❌ ERROR: No data extracted!")
else:
    np.save(OUTPUT_X, X)
    np.save(OUTPUT_Y, y)

    with open(OUTPUT_LABELS, "w") as f:
        json.dump(label_map, f, indent=2)

    print("\n✅ Feature extraction completed")
    print("📦 X shape:", X.shape)
    print("🏷 y shape:", y.shape)
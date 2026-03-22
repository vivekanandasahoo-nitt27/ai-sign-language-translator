import cv2
import numpy as np
import mediapipe as mp
import json
import time
from collections import deque
from tensorflow.keras.models import load_model
from services.letter_live import predict_letter

from services.sentence_builder import SentenceBuilder

model = load_model("best_model.h5")

with open("labels.json") as f:
    label_map = json.load(f)

inv_map = {v: k for k, v in label_map.items()}

mp_hands = mp.solutions.hands
mp_pose = mp.solutions.pose
mp_draw = mp.solutions.drawing_utils

hands = mp_hands.Hands()
pose = mp_pose.Pose()

buffer = deque(maxlen=6)
current_word = ""
confidence = 0

sentence_builder = SentenceBuilder()

latest_data = {
    "word": "",
    "sentence": "",
    "final": ""
}


def process_frame(frame):
    global current_word, confidence

    image = cv2.resize(frame, (160, 160))
    image_rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)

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
        pose_flag = 1
    else:
        pose_points = np.zeros((6,3))
        center = hand_points[0]
        scale = np.linalg.norm(hand_points[0] - hand_points[9])
        pose_flag = 0

    if scale < 1e-4:
        scale = 1.0

    all_points = np.vstack([hand_points, pose_points])
    all_points = (all_points - center) / scale
    features = all_points.flatten()
    features = np.append(features, pose_flag)
    features = np.expand_dims(features, axis=0)

    pred = model.predict(features, verbose=0)
    pred_class = np.argmax(pred)
    confidence = np.max(pred)

    word = inv_map[pred_class]

    buffer.append(word)
    final_output = ""

    if buffer.count(word) > 4 and confidence > 0.8 and word != "discuss_throw":
        final_output = word
        
    else:
        letter, letter_conf = predict_letter(frame)

        if letter != "" and letter_conf > 0.8:
            final_output = letter
        else:
            final_output = ""

    # update current_word
    current_word = final_output

    return current_word, confidence


def generate_frames():
    cap = cv2.VideoCapture(0)
    frame_count = 0
    while True:
        success, frame = cap.read()
        if not success:
            break
        frame_count += 1

        if frame_count % 2 != 0:
            continue
        

        word, conf = process_frame(frame)

        final_sentence = sentence_builder.update(word, conf)

        latest_data["word"] = word
        latest_data["sentence"] = " ".join(sentence_builder.words)
        latest_data["final"] = final_sentence

        _, buffer_img = cv2.imencode('.jpg', frame)
        frame_bytes = buffer_img.tobytes()

        yield (b'--frame\r\n'
               b'Content-Type: image/jpeg\r\n\r\n' + frame_bytes + b'\r\n')


def get_latest_data():
    return latest_data

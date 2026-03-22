import os
import shutil

INPUT_DIR = "Dataset_train/Dataset_train"
OUTPUT_DIR = "dataset_clean"

os.makedirs(OUTPUT_DIR, exist_ok=True)

def get_label(filename):
    return filename.split(".")[0].lower()

for file in os.listdir(INPUT_DIR):
    if not file.lower().endswith((".jpg", ".png", ".jpeg")):
        continue

    label = get_label(file)

    class_dir = os.path.join(OUTPUT_DIR, label)
    os.makedirs(class_dir, exist_ok=True)

    src = os.path.join(INPUT_DIR, file)
    dst = os.path.join(class_dir, file)

    shutil.copy(src, dst)

print("✅ Dataset organized word-wise")
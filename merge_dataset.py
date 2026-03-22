import os
import shutil

DATASET_DIR = "dataset_clean"

folders = os.listdir(DATASET_DIR)

for folder in folders:
    base = ''.join([c for c in folder if not c.isdigit()])

    base_path = os.path.join(DATASET_DIR, base)
    current_path = os.path.join(DATASET_DIR, folder)

    if base != folder:
        os.makedirs(base_path, exist_ok=True)

        for file in os.listdir(current_path):
            src = os.path.join(current_path, file)
            dst = os.path.join(base_path, file)

            shutil.move(src, dst)

        os.rmdir(current_path)

print("✅ Merging completed")
import albumentations as A
import cv2
import os
from tqdm import tqdm

# ================= CONFIG =================
INPUT_DIR = r"D:\DATASET\archive\dataset_clean"
OUTPUT_DIR = r"D:\DATASET\archive\dataset_aug"
TARGET_PER_CLASS = 600
IMG_SIZE = 224

os.makedirs(OUTPUT_DIR, exist_ok=True)

# ================= SAFE AUGMENTATION =================
transform = A.Compose([

    # Mirror (VERY IMPORTANT)
    A.HorizontalFlip(p=0.5),

    # Small safe affine (pose-friendly)
    A.Affine(
        rotate=(-12, 12),
        scale=(0.97, 1.03),
        translate_percent=(0.02, 0.02),
        p=0.7
    ),

    # Light brightness (natural)
    A.RandomBrightnessContrast(
        brightness_limit=0.15,
        contrast_limit=0.15,
        p=0.5
    ),

])

# ================= PROCESS =================
for label in os.listdir(INPUT_DIR):

    class_path = os.path.join(INPUT_DIR, label)
    if not os.path.isdir(class_path):
        continue

    out_class = os.path.join(OUTPUT_DIR, label)
    os.makedirs(out_class, exist_ok=True)

    images = [img for img in os.listdir(class_path)
              if img.lower().endswith((".jpg", ".jpeg", ".png"))]

    if len(images) == 0:
        print(f"⚠️ Skipping empty class: {label}")
        continue

    print(f"\n📂 Processing: {label} ({len(images)} images)")

    count = 0
    aug_per_image = max(1, TARGET_PER_CLASS // len(images))

    for img_idx, img_name in enumerate(tqdm(images)):

        try:
            img_path = os.path.join(class_path, img_name)
            image = cv2.imread(img_path)

            if image is None:
                print("❌ Failed to read:", img_name)
                continue

            # Resize before augmentation (important)
            image = cv2.resize(image, (256, 256))

            # ================= SAVE ORIGINAL =================
            orig = cv2.resize(image, (IMG_SIZE, IMG_SIZE))

            cv2.imwrite(
                os.path.join(out_class, f"{label}_orig_{img_idx}.jpg"),
                orig
            )
            count += 1

            # ================= AUGMENT =================
            for i in range(aug_per_image):

                augmented = transform(image=image)
                aug_img = augmented["image"]

                # Final resize (consistency)
                aug_img = cv2.resize(aug_img, (IMG_SIZE, IMG_SIZE))

                cv2.imwrite(
                    os.path.join(out_class, f"{label}_aug_{img_idx}_{i}.jpg"),
                    aug_img
                )

                count += 1

                if count >= TARGET_PER_CLASS:
                    break

            if count >= TARGET_PER_CLASS:
                break

        except Exception as e:
            print("💥 Error in:", img_name)
            continue

print("\n✅ Augmentation + Balancing Completed")

# ================= VERIFY =================
print("\n📊 Checking class balance:")
for label in os.listdir(OUTPUT_DIR):
    path = os.path.join(OUTPUT_DIR, label)
    if os.path.isdir(path):
        print(label, len(os.listdir(path)))
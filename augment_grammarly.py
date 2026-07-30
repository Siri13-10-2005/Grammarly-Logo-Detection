import cv2
import os
import numpy as np
import random

INPUT_FOLDER = "classifier_dataset/grammarly"
OUTPUT_FOLDER = "classifier_dataset/grammarly_augmented"

AUGMENTATIONS_PER_IMAGE = 30

os.makedirs(OUTPUT_FOLDER, exist_ok=True)


def augment_image(image):
    results = []

    h, w = image.shape[:2]

    for _ in range(AUGMENTATIONS_PER_IMAGE):

        img = image.copy()

        # -----------------------------------
        # 1. Small rotation
        # -----------------------------------
        angle = random.uniform(-7, 7)

        matrix = cv2.getRotationMatrix2D(
            (w // 2, h // 2),
            angle,
            1.0
        )

        img = cv2.warpAffine(
            img,
            matrix,
            (w, h),
            borderMode=cv2.BORDER_CONSTANT,
            borderValue=(255, 255, 255)
        )

        # -----------------------------------
        # 2. Brightness / contrast
        # -----------------------------------
        alpha = random.uniform(0.85, 1.15)
        beta = random.randint(-15, 15)

        img = cv2.convertScaleAbs(
            img,
            alpha=alpha,
            beta=beta
        )

        # -----------------------------------
        # 3. Sometimes blur slightly
        # -----------------------------------
        if random.random() < 0.35:
            img = cv2.GaussianBlur(
                img,
                (3, 3),
                0
            )

        # -----------------------------------
        # 4. Small scale variation
        # -----------------------------------
        scale = random.uniform(0.85, 1.10)

        new_w = max(10, int(w * scale))
        new_h = max(10, int(h * scale))

        resized = cv2.resize(
            img,
            (new_w, new_h),
            interpolation=cv2.INTER_AREA
        )

        # Put back onto white canvas
        canvas = np.full(
            (h, w, 3),
            255,
            dtype=np.uint8
        )

        if new_w > w or new_h > h:
            resized = cv2.resize(
                resized,
                (w, h),
                interpolation=cv2.INTER_AREA
            )

            canvas = resized

        else:

            x = (w - new_w) // 2
            y = (h - new_h) // 2

            canvas[
                y:y + new_h,
                x:x + new_w
            ] = resized

        # -----------------------------------
        # 5. Tiny image noise
        # -----------------------------------
        if random.random() < 0.25:

            noise = np.random.normal(
                0,
                3,
                canvas.shape
            )

            canvas = np.clip(
                canvas.astype(np.float32) + noise,
                0,
                255
            ).astype(np.uint8)

        results.append(canvas)

    return results


files = [
    f for f in os.listdir(INPUT_FOLDER)
    if f.lower().endswith(
        (".png", ".jpg", ".jpeg")
    )
]

print("=" * 50)
print("GRAMMARLY DATA AUGMENTATION")
print("=" * 50)

print(f"\nOriginal images : {len(files)}")
print(
    f"Augmentations per image : "
    f"{AUGMENTATIONS_PER_IMAGE}"
)

total = 0

for filename in files:

    path = os.path.join(
        INPUT_FOLDER,
        filename
    )

    image = cv2.imread(path)

    if image is None:
        print(f"Could not read: {filename}")
        continue

    # Save original too
    original_name = (
        f"original_{filename}"
    )

    cv2.imwrite(
        os.path.join(
            OUTPUT_FOLDER,
            original_name
        ),
        image
    )

    total += 1

    augmented = augment_image(image)

    base = os.path.splitext(filename)[0]

    for i, aug in enumerate(augmented):

        output_name = (
            f"{base}_aug_{i:03d}.png"
        )

        cv2.imwrite(
            os.path.join(
                OUTPUT_FOLDER,
                output_name
            ),
            aug
        )

        total += 1

print("\n" + "=" * 50)
print("AUGMENTATION COMPLETE")
print("=" * 50)

print(f"Total images generated : {total}")
print(f"Saved in : {OUTPUT_FOLDER}")
print("=" * 50)
import cv2
import numpy as np
import os
import glob


def find_green_candidates(image):
    hsv = cv2.cvtColor(image, cv2.COLOR_BGR2HSV)

    lower_green = np.array([35, 50, 50])
    upper_green = np.array([95, 255, 255])

    mask = cv2.inRange(hsv, lower_green, upper_green)

    contours, _ = cv2.findContours(
        mask,
        cv2.RETR_EXTERNAL,
        cv2.CHAIN_APPROX_SIMPLE
    )

    candidates = []

    for contour in contours:
        x, y, w, h = cv2.boundingRect(contour)
        area = cv2.contourArea(contour)

        if area < 20:
            continue

        if not (8 <= w <= 80 and 8 <= h <= 80):
            continue

        aspect_ratio = w / float(h)

        if not (0.5 <= aspect_ratio <= 2.0):
            continue

        box_area = w * h

        if box_area == 0:
            continue

        fill_ratio = area / float(box_area)

        if fill_ratio < 0.15:
            continue

        candidates.append((x, y, w, h))

    return candidates


def collect_from_folder(folder, output_folder):
    os.makedirs(output_folder, exist_ok=True)

    image_extensions = [
        "*.png",
        "*.jpg",
        "*.jpeg"
    ]

    image_paths = []

    for extension in image_extensions:
        image_paths.extend(
            glob.glob(
                os.path.join(folder, extension)
            )
        )

    print(f"Images found: {len(image_paths)}")

    counter = 1

    for image_path in image_paths:

        image = cv2.imread(image_path)

        if image is None:
            print("Could not read:", image_path)
            continue

        candidates = find_green_candidates(image)

        print(
            os.path.basename(image_path),
            "->",
            len(candidates),
            "candidates"
        )

        for x, y, w, h in candidates:

            # Padding gives classifier some context
            padding = 10

            x1 = max(0, x - padding)
            y1 = max(0, y - padding)

            x2 = min(
                image.shape[1],
                x + w + padding
            )

            y2 = min(
                image.shape[0],
                y + h + padding
            )

            crop = image[y1:y2, x1:x2]

            filename = (
                f"candidate_{counter:03d}.png"
            )

            output_path = os.path.join(
                output_folder,
                filename
            )

            cv2.imwrite(
                output_path,
                crop
            )

            counter += 1

    print()
    print("------------------------------")
    print("Candidate collection finished")
    print("------------------------------")
    print(f"Total candidates: {counter - 1}")
    print(f"Saved inside: {output_folder}")


if __name__ == "__main__":

    # Temporary folder.
    # We will manually separate these afterward.

    output_folder = "classifier_dataset/unsorted"

    print("Collecting TRAIN candidates...")

    collect_from_folder(
        "dataset/images/train",
        output_folder
    )
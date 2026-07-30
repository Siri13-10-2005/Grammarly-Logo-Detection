import os
import cv2
import pickle
import numpy as np

from skimage.feature import hog
from sklearn.svm import SVC
from sklearn.model_selection import train_test_split
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix
)


# ============================================================
# CONFIGURATION
# ============================================================

DATASET_PATH = "classifier_dataset"

# Original real Grammarly logo crops
GRAMMARLY_FOLDER = os.path.join(
    DATASET_PATH,
    "grammarly"
)

# Augmented Grammarly logo crops that you already generated
GRAMMARLY_AUGMENTED_FOLDER = os.path.join(
    DATASET_PATH,
    "grammarly_augmented"
)

# False positives / non-Grammarly icons
NOT_GRAMMARLY_FOLDER = os.path.join(
    DATASET_PATH,
    "not_grammarly"
)

MODEL_PATH = "grammarly_classifier.pkl"

IMAGE_SIZE = (64, 64)

RANDOM_STATE = 42


# ============================================================
# FEATURE EXTRACTION
#
# IMPORTANT:
# This must remain identical to the feature extraction used
# inside detect_grammarly.py.
# ============================================================

def extract_features(image, image_size=IMAGE_SIZE):

    if image is None:
        raise ValueError("Image is None")

    # --------------------------------------------------------
    # Resize
    # --------------------------------------------------------

    image = cv2.resize(
        image,
        image_size,
        interpolation=cv2.INTER_AREA
    )

    # --------------------------------------------------------
    # HOG SHAPE FEATURES
    # --------------------------------------------------------

    gray = cv2.cvtColor(
        image,
        cv2.COLOR_BGR2GRAY
    )

    hog_features = hog(
        gray,
        orientations=9,
        pixels_per_cell=(8, 8),
        cells_per_block=(2, 2),
        block_norm="L2-Hys",
        feature_vector=True
    )

    # --------------------------------------------------------
    # HSV COLOUR FEATURES
    # --------------------------------------------------------

    hsv = cv2.cvtColor(
        image,
        cv2.COLOR_BGR2HSV
    )

    colour_features = np.array(
        [
            np.mean(hsv[:, :, 0]),
            np.mean(hsv[:, :, 1]),
            np.mean(hsv[:, :, 2])
        ],
        dtype=np.float32
    )

    # --------------------------------------------------------
    # Combine shape + colour
    # --------------------------------------------------------

    features = np.concatenate(
        [
            hog_features,
            colour_features
        ]
    )

    return features.astype(np.float32)


# ============================================================
# LOAD IMAGES FROM FOLDER
# ============================================================

def load_images(folder_path):

    images = []
    filenames = []

    valid_extensions = (
        ".png",
        ".jpg",
        ".jpeg",
        ".bmp",
        ".webp"
    )

    if not os.path.exists(folder_path):

        print()
        print(
            f"WARNING: Folder not found: "
            f"{folder_path}"
        )

        return images, filenames

    for filename in sorted(os.listdir(folder_path)):

        if not filename.lower().endswith(
            valid_extensions
        ):
            continue

        image_path = os.path.join(
            folder_path,
            filename
        )

        image = cv2.imread(
            image_path,
            cv2.IMREAD_COLOR
        )

        if image is None:

            print(
                f"WARNING: Could not read "
                f"{image_path}"
            )

            continue

        # Ignore completely tiny/corrupt images
        height, width = image.shape[:2]

        if width < 5 or height < 5:

            print(
                f"WARNING: Image too small: "
                f"{filename}"
            )

            continue

        images.append(image)

        filenames.append(filename)

    return images, filenames


# ============================================================
# CONVERT IMAGES TO FEATURE VECTORS
# ============================================================

def images_to_features(
    images,
    label
):

    features = []
    labels = []

    for image in images:

        try:

            feature_vector = extract_features(
                image
            )

            features.append(
                feature_vector
            )

            labels.append(
                label
            )

        except Exception as error:

            print(
                f"WARNING: Feature extraction "
                f"failed: {error}"
            )

    return features, labels


# ============================================================
# PRINT DATASET INFORMATION
# ============================================================

def print_dataset_information(
    grammarly_images,
    augmented_images,
    negative_images
):

    print()
    print(
        "==============================================="
    )
    print(
        "                DATASET SUMMARY"
    )
    print(
        "==============================================="
    )

    print()

    print(
        f"Original Grammarly images  : "
        f"{len(grammarly_images)}"
    )

    print(
        f"Augmented Grammarly images : "
        f"{len(augmented_images)}"
    )

    print(
        f"Not-Grammarly images       : "
        f"{len(negative_images)}"
    )

    print()

    print(
        f"Total positive images      : "
        f"{len(grammarly_images) + len(augmented_images)}"
    )

    print(
        f"Total negative images      : "
        f"{len(negative_images)}"
    )


# ============================================================
# MAIN TRAINING
# ============================================================

def main():

    print()
    print(
        "======================================================="
    )
    print(
        "          GRAMMARLY CLASSIFIER TRAINING"
    )
    print(
        "======================================================="
    )

    print()
    print(
        "Method : HOG + HSV + RBF-SVM"
    )

    print(
        f"Image size : "
        f"{IMAGE_SIZE[0]} x {IMAGE_SIZE[1]}"
    )

    print()

    # ========================================================
    # LOAD ORIGINAL POSITIVE IMAGES
    # ========================================================

    (
        grammarly_images,
        grammarly_names
    ) = load_images(
        GRAMMARLY_FOLDER
    )

    # ========================================================
    # LOAD PRE-GENERATED AUGMENTED POSITIVE IMAGES
    # ========================================================

    (
        augmented_images,
        augmented_names
    ) = load_images(
        GRAMMARLY_AUGMENTED_FOLDER
    )

    # ========================================================
    # LOAD NEGATIVE IMAGES
    # ========================================================

    (
        negative_images,
        negative_names
    ) = load_images(
        NOT_GRAMMARLY_FOLDER
    )

    # ========================================================
    # DATASET SUMMARY
    # ========================================================

    print_dataset_information(
        grammarly_images,
        augmented_images,
        negative_images
    )

    # ========================================================
    # BASIC CHECKS
    # ========================================================

    if len(grammarly_images) < 2:

        print()
        print(
            "ERROR: At least 2 ORIGINAL Grammarly "
            "images are required."
        )

        return

    if len(negative_images) < 2:

        print()
        print(
            "ERROR: At least 2 Not-Grammarly "
            "images are required."
        )

        return

    if len(augmented_images) == 0:

        print()
        print(
            "WARNING: No augmented Grammarly images "
            "were found."
        )

        print(
            f"Expected folder: "
            f"{GRAMMARLY_AUGMENTED_FOLDER}"
        )

        print()

        print(
            "Training will continue using only "
            "original Grammarly images."
        )

    # ========================================================
    # IMPORTANT:
    #
    # Split ORIGINAL Grammarly images first.
    #
    # We do NOT put generated augmented images into the test
    # set because they are synthetic variations of originals.
    #
    # Test set should contain real untouched examples.
    # ========================================================

    (
        positive_train_original,
        positive_test
    ) = train_test_split(
        grammarly_images,
        test_size=0.25,
        random_state=RANDOM_STATE
    )

    # ========================================================
    # SPLIT NEGATIVE IMAGES
    # ========================================================

    (
        negative_train,
        negative_test
    ) = train_test_split(
        negative_images,
        test_size=0.25,
        random_state=RANDOM_STATE
    )

    # ========================================================
    # POSITIVE TRAINING SET
    #
    # Original training images
    # +
    # all pre-generated augmented images
    # ========================================================

    positive_train = (
        positive_train_original
        +
        augmented_images
    )

    print()
    print(
        "==============================================="
    )
    print(
        "                TRAIN / TEST"
    )
    print(
        "==============================================="
    )

    print()

    print(
        f"Original positive train : "
        f"{len(positive_train_original)}"
    )

    print(
        f"Augmented positive train: "
        f"{len(augmented_images)}"
    )

    print(
        f"Total positive train    : "
        f"{len(positive_train)}"
    )

    print(
        f"Positive test           : "
        f"{len(positive_test)}"
    )

    print()

    print(
        f"Negative train          : "
        f"{len(negative_train)}"
    )

    print(
        f"Negative test           : "
        f"{len(negative_test)}"
    )

    # ========================================================
    # EXTRACT POSITIVE TRAIN FEATURES
    # ========================================================

    print()
    print(
        "Extracting positive training features..."
    )

    (
        positive_train_features,
        positive_train_labels
    ) = images_to_features(
        positive_train,
        1
    )

    # ========================================================
    # EXTRACT NEGATIVE TRAIN FEATURES
    # ========================================================

    print(
        "Extracting negative training features..."
    )

    (
        negative_train_features,
        negative_train_labels
    ) = images_to_features(
        negative_train,
        0
    )

    # ========================================================
    # BUILD TRAINING SET
    # ========================================================

    X_train = np.array(
        positive_train_features
        +
        negative_train_features,
        dtype=np.float32
    )

    y_train = np.array(
        positive_train_labels
        +
        negative_train_labels,
        dtype=np.int32
    )

    # ========================================================
    # TEST FEATURES
    # ========================================================

    print(
        "Extracting testing features..."
    )

    (
        positive_test_features,
        positive_test_labels
    ) = images_to_features(
        positive_test,
        1
    )

    (
        negative_test_features,
        negative_test_labels
    ) = images_to_features(
        negative_test,
        0
    )

    X_test = np.array(
        positive_test_features
        +
        negative_test_features,
        dtype=np.float32
    )

    y_test = np.array(
        positive_test_labels
        +
        negative_test_labels,
        dtype=np.int32
    )

    # ========================================================
    # SAFETY CHECK
    # ========================================================

    if len(X_train) == 0:

        print(
            "ERROR: No training features generated."
        )

        return

    if len(X_test) == 0:

        print(
            "ERROR: No testing features generated."
        )

        return

    print()
    print(
        "==============================================="
    )
    print(
        "                FEATURE DATA"
    )
    print(
        "==============================================="
    )

    print()

    print(
        f"Positive training samples : "
        f"{len(positive_train_features)}"
    )

    print(
        f"Negative training samples : "
        f"{len(negative_train_features)}"
    )

    print(
        f"Total training samples    : "
        f"{len(X_train)}"
    )

    print(
        f"Total testing samples     : "
        f"{len(X_test)}"
    )

    print(
        f"Feature vector size       : "
        f"{X_train.shape[1]}"
    )

    # ========================================================
    # TRAIN SVM
    # ========================================================

    print()
    print(
        "==============================================="
    )
    print(
        "                  TRAINING"
    )
    print(
        "==============================================="
    )

    print()

    print(
        "Training RBF-SVM classifier..."
    )

    classifier = SVC(
        kernel="rbf",

        # Stronger separation between Grammarly and
        # visually similar non-Grammarly icons.
        C=15,

        gamma="scale",

        probability=True,

        # Important because the number of augmented positive
        # samples may be much larger than negatives.
        class_weight="balanced",

        random_state=RANDOM_STATE
    )

    classifier.fit(
        X_train,
        y_train
    )

    print(
        "Training complete."
    )

    # ========================================================
    # EVALUATION
    # ========================================================

    predictions = classifier.predict(
        X_test
    )

    probabilities = classifier.predict_proba(
        X_test
    )

    accuracy = accuracy_score(
        y_test,
        predictions
    )

    print()
    print(
        "======================================================="
    )
    print(
        "                CLASSIFIER RESULTS"
    )
    print(
        "======================================================="
    )

    print()

    print(
        f"Accuracy: "
        f"{accuracy * 100:.2f}%"
    )

    print()

    print(
        classification_report(
            y_test,
            predictions,
            target_names=[
                "Not Grammarly",
                "Grammarly"
            ],
            zero_division=0
        )
    )

    # ========================================================
    # CONFUSION MATRIX
    # ========================================================

    matrix = confusion_matrix(
        y_test,
        predictions,
        labels=[0, 1]
    )

    print(
        "Confusion Matrix:"
    )

    print()

    print(
        "                 Predicted"
    )

    print(
        "                 NOT     GRAMMARLY"
    )

    print(
        f"Actual NOT       "
        f"{matrix[0][0]:4d}     "
        f"{matrix[0][1]:4d}"
    )

    print(
        f"Actual GRAMMARLY "
        f"{matrix[1][0]:4d}     "
        f"{matrix[1][1]:4d}"
    )

    # ========================================================
    # FALSE POSITIVE INFORMATION
    # ========================================================

    true_negatives = matrix[0][0]
    false_positives = matrix[0][1]

    false_negatives = matrix[1][0]
    true_positives = matrix[1][1]

    print()

    print(
        f"True negatives  : "
        f"{true_negatives}"
    )

    print(
        f"False positives : "
        f"{false_positives}"
    )

    print(
        f"False negatives : "
        f"{false_negatives}"
    )

    print(
        f"True positives  : "
        f"{true_positives}"
    )

    # ========================================================
    # DISPLAY TEST PROBABILITIES
    # ========================================================

    print()
    print(
        "======================================================="
    )
    print(
        "             TEST SAMPLE PROBABILITIES"
    )
    print(
        "======================================================="
    )

    print()

    # Find which probability column corresponds to class 1
    grammarly_probability_index = list(
        classifier.classes_
    ).index(1)

    for index in range(len(X_test)):

        probability = probabilities[
            index
        ][
            grammarly_probability_index
        ]

        actual = (
            "GRAMMARLY"
            if y_test[index] == 1
            else "NOT GRAMMARLY"
        )

        predicted = (
            "GRAMMARLY"
            if predictions[index] == 1
            else "NOT GRAMMARLY"
        )

        print(
            f"Sample {index + 1:03d} | "
            f"Actual: {actual:13s} | "
            f"Predicted: {predicted:13s} | "
            f"P(Grammarly): {probability:.3f}"
        )

    # ========================================================
    # SAVE MODEL
    #
    # We save metadata as well because your detector may need
    # image size / feature type information.
    # ========================================================

    model_data = {

        "classifier":
            classifier,

        "image_size":
            IMAGE_SIZE,

        "feature_type":
            "HOG + HSV",

        "grammarly_class":
            1,

        "not_grammarly_class":
            0,

        "classes":
            classifier.classes_.tolist(),

        "training_positive_samples":
            len(positive_train_features),

        "training_negative_samples":
            len(negative_train_features)
    }

    with open(
        MODEL_PATH,
        "wb"
    ) as file:

        pickle.dump(
            model_data,
            file
        )

    # ========================================================
    # VERIFY SAVED MODEL
    # ========================================================

    print()
    print(
        "Verifying saved model..."
    )

    with open(
        MODEL_PATH,
        "rb"
    ) as file:

        loaded_model_data = pickle.load(
            file
        )

    if not isinstance(
        loaded_model_data,
        dict
    ):

        print(
            "ERROR: Saved model format is incorrect."
        )

        return

    if "classifier" not in loaded_model_data:

        print(
            "ERROR: classifier missing from saved model."
        )

        return

    loaded_classifier = (
        loaded_model_data["classifier"]
    )

    if not hasattr(
        loaded_classifier,
        "predict"
    ):

        print(
            "ERROR: Loaded classifier does not "
            "support predict()."
        )

        return

    if not hasattr(
        loaded_classifier,
        "predict_proba"
    ):

        print(
            "ERROR: Loaded classifier does not "
            "support predict_proba()."
        )

        return

    print(
        "Saved classifier verified successfully."
    )

    # ========================================================
    # FINISHED
    # ========================================================

    print()
    print(
        "======================================================="
    )
    print(
        "             MODEL SAVED SUCCESSFULLY"
    )
    print(
        "======================================================="
    )

    print()

    print(
        f"Model saved to: "
        f"{MODEL_PATH}"
    )

    print()

    print(
        "Next command:"
    )

    print()

    print(
        "python detect_grammarly.py test7.png"
    )

    print()


# ============================================================
# START
# ============================================================

if __name__ == "__main__":
    main()
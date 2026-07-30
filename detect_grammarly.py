import cv2
import numpy as np
import pickle
import sys
import os

from skimage.feature import hog


# ============================================================
# CONFIGURATION
# ============================================================

MODEL_PATH = "grammarly_classifier.pkl"

GRAMMARLY_REFERENCE_FOLDER = os.path.join(
    "classifier_dataset",
    "grammarly"
)


# ============================================================
# WEBSITE REGION
# ============================================================

WEBSITE_TOP_PERCENT = 0.15
WEBSITE_BOTTOM_PERCENT = 0.94


# ============================================================
# NORMAL DETECTION THRESHOLDS
# ============================================================

SVM_THRESHOLD = 0.55
STRUCTURE_THRESHOLD = 0.60
INNER_G_THRESHOLD = 0.80
FINAL_THRESHOLD = 0.62

SVM_HARD_REJECT_THRESHOLD = 0.20


# ============================================================
# TINY LOGO THRESHOLDS
# ============================================================

# Tiny logos lose detail after browser zoom-out.
# Therefore tiny detections are first treated as provisional
# candidates and are verified across multiple scales.

TINY_SVM_THRESHOLD = 0.55
TINY_STRUCTURE_THRESHOLD = 0.52
TINY_INNER_G_THRESHOLD = 0.58
TINY_FINAL_THRESHOLD = 0.62

TINY_GEOMETRY_THRESHOLD = 0.45

# Tiny candidate must contain actual green/teal.
TINY_GREEN_RATIO_THRESHOLD = 0.10

# Reject strongly blue/cyan objects.
TINY_BLUE_RATIO_THRESHOLD = 0.25

# Anything this small in ORIGINAL screenshot coordinates
# is considered tiny.
TINY_ORIGINAL_SIZE = 18


# ============================================================
# CROSS-SCALE TINY VERIFICATION
# ============================================================

# A tiny object should normally appear at multiple scan scales.
# A single isolated high-scoring green icon is not enough.

TINY_MIN_SCALE_CONFIRMATIONS = 2

# At least one scale must provide stronger evidence.
TINY_STRONG_SVM = 0.70
TINY_STRONG_STRUCTURE = 0.60
TINY_STRONG_INNER_G = 0.65
TINY_STRONG_FINAL = 0.68

# Maximum distance between centers of detections, measured in
# ORIGINAL screenshot pixels, for them to be treated as the
# same tiny object.
TINY_CLUSTER_CENTER_DISTANCE = 10.0


# ============================================================
# MULTI-SCALE SETTINGS
# ============================================================

DETECTION_SCALES = [
    1.0,
    2.0,
    3.0,
    4.0
]


# ============================================================
# CANDIDATE SETTINGS
# ============================================================

MIN_SIZE = 3
MAX_SIZE = 350

CROP_PADDING_RATIO = 0.20
MIN_PADDING = 4

NORMALIZED_SIZE = 64


# ============================================================
# LOAD CLASSIFIER
# ============================================================

def load_model():

    if not os.path.exists(MODEL_PATH):

        print(
            f"ERROR: Model not found: {MODEL_PATH}"
        )

        return None

    try:

        with open(MODEL_PATH, "rb") as file:
            model_data = pickle.load(file)

        print("Classifier loaded successfully.")

        return model_data

    except Exception as error:

        print(
            f"ERROR loading classifier: {error}"
        )

        return None


# ============================================================
# HOG FEATURE EXTRACTION
#
# IMPORTANT:
# Kept compatible with your existing trained classifier.
# ============================================================

def extract_features(image, image_size=(64, 64)):

    image = cv2.resize(
        image,
        image_size,
        interpolation=cv2.INTER_AREA
    )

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

    return np.concatenate(
        [
            hog_features,
            colour_features
        ]
    )


# ============================================================
# GREEN / TEAL MASK
# ============================================================

def create_green_mask(image):

    hsv = cv2.cvtColor(
        image,
        cv2.COLOR_BGR2HSV
    )

    lower_green = np.array(
        [30, 35, 30],
        dtype=np.uint8
    )

    upper_green = np.array(
        [105, 255, 255],
        dtype=np.uint8
    )

    mask = cv2.inRange(
        hsv,
        lower_green,
        upper_green
    )

    return mask


# ============================================================
# GREEN RATIO
# ============================================================

def calculate_green_ratio(image):

    if image is None or image.size == 0:
        return 0.0

    mask = create_green_mask(image)

    total_pixels = mask.size

    if total_pixels <= 0:
        return 0.0

    green_pixels = np.count_nonzero(mask)

    return green_pixels / float(total_pixels)


# ============================================================
# BLUE / CYAN RATIO
# ============================================================

def calculate_blue_ratio(image):

    if image is None or image.size == 0:
        return 0.0

    hsv = cv2.cvtColor(
        image,
        cv2.COLOR_BGR2HSV
    )

    lower_blue = np.array(
        [90, 40, 35],
        dtype=np.uint8
    )

    upper_blue = np.array(
        [135, 255, 255],
        dtype=np.uint8
    )

    mask = cv2.inRange(
        hsv,
        lower_blue,
        upper_blue
    )

    total_pixels = mask.size

    if total_pixels <= 0:
        return 0.0

    blue_pixels = np.count_nonzero(mask)

    return blue_pixels / float(total_pixels)


# ============================================================
# FIND GREEN CANDIDATES
# ============================================================

def find_candidates(
    image,
    apply_website_region=True
):

    height, width = image.shape[:2]

    website_top = int(
        height * WEBSITE_TOP_PERCENT
    )

    website_bottom = int(
        height * WEBSITE_BOTTOM_PERCENT
    )

    mask = create_green_mask(image)

    if apply_website_region:

        mask[:website_top, :] = 0
        mask[website_bottom:, :] = 0

    kernel = np.ones(
        (2, 2),
        dtype=np.uint8
    )

    cleaned = cv2.morphologyEx(
        mask,
        cv2.MORPH_OPEN,
        kernel
    )

    cleaned = cv2.morphologyEx(
        cleaned,
        cv2.MORPH_CLOSE,
        kernel
    )

    contours, _ = cv2.findContours(
        cleaned,
        cv2.RETR_EXTERNAL,
        cv2.CHAIN_APPROX_SIMPLE
    )

    candidates = []

    for contour in contours:

        x, y, w, h = cv2.boundingRect(
            contour
        )

        area = cv2.contourArea(
            contour
        )

        if apply_website_region:

            if y < website_top:
                continue

            if y + h > website_bottom:
                continue

        if area < 3:
            continue

        if w < MIN_SIZE or h < MIN_SIZE:
            continue

        if w > MAX_SIZE or h > MAX_SIZE:
            continue

        aspect_ratio = w / float(h)

        if not (
            0.30 <= aspect_ratio <= 3.0
        ):
            continue

        box_area = w * h

        if box_area <= 0:
            continue

        fill_ratio = area / float(box_area)

        if fill_ratio < 0.04:
            continue

        candidates.append(
            (x, y, w, h)
        )

    return (
        candidates,
        cleaned,
        website_top,
        website_bottom
    )


# ============================================================
# EXTRACT MAIN GREEN OBJECT
# ============================================================

def extract_green_object(image):

    if image is None:
        return None

    if image.size == 0:
        return None

    mask = create_green_mask(image)

    contours, _ = cv2.findContours(
        mask,
        cv2.RETR_EXTERNAL,
        cv2.CHAIN_APPROX_SIMPLE
    )

    if not contours:
        return None

    largest = max(
        contours,
        key=cv2.contourArea
    )

    if cv2.contourArea(largest) < 2:
        return None

    x, y, w, h = cv2.boundingRect(
        largest
    )

    if w <= 0 or h <= 0:
        return None

    padding = max(
        2,
        int(max(w, h) * 0.12)
    )

    x1 = max(
        0,
        x - padding
    )

    y1 = max(
        0,
        y - padding
    )

    x2 = min(
        image.shape[1],
        x + w + padding
    )

    y2 = min(
        image.shape[0],
        y + h + padding
    )

    icon = image[
        y1:y2,
        x1:x2
    ]

    if icon.size == 0:
        return None

    return icon


# ============================================================
# NORMALIZE ICON WITHOUT STRETCHING
# ============================================================

def normalize_icon(icon):

    if icon is None:
        return None

    if icon.size == 0:
        return None

    h, w = icon.shape[:2]

    if h <= 0 or w <= 0:
        return None

    available_size = NORMALIZED_SIZE - 10

    scale = (
        available_size /
        float(max(w, h))
    )

    new_w = max(
        1,
        int(w * scale)
    )

    new_h = max(
        1,
        int(h * scale)
    )

    interpolation = (
        cv2.INTER_CUBIC
        if max(w, h) < 20
        else cv2.INTER_AREA
    )

    resized = cv2.resize(
        icon,
        (new_w, new_h),
        interpolation=interpolation
    )

    canvas = np.full(
        (
            NORMALIZED_SIZE,
            NORMALIZED_SIZE,
            3
        ),
        255,
        dtype=np.uint8
    )

    x_offset = (
        NORMALIZED_SIZE - new_w
    ) // 2

    y_offset = (
        NORMALIZED_SIZE - new_h
    ) // 2

    canvas[
        y_offset:y_offset + new_h,
        x_offset:x_offset + new_w
    ] = resized

    return canvas


# ============================================================
# STRUCTURAL DESCRIPTOR
# ============================================================

def create_structure_descriptor(icon):

    normalized = normalize_icon(
        icon
    )

    if normalized is None:
        return None

    hsv = cv2.cvtColor(
        normalized,
        cv2.COLOR_BGR2HSV
    )

    gray = cv2.cvtColor(
        normalized,
        cv2.COLOR_BGR2GRAY
    )

    green_mask = cv2.inRange(
        hsv,
        np.array(
            [30, 35, 30],
            dtype=np.uint8
        ),
        np.array(
            [105, 255, 255],
            dtype=np.uint8
        )
    )

    white_mask = cv2.inRange(
        hsv,
        np.array(
            [0, 0, 150],
            dtype=np.uint8
        ),
        np.array(
            [179, 110, 255],
            dtype=np.uint8
        )
    )

    expanded_green = cv2.dilate(
        green_mask,
        np.ones(
            (7, 7),
            dtype=np.uint8
        ),
        iterations=1
    )

    internal_white = cv2.bitwise_and(
        white_mask,
        expanded_green
    )

    edges = cv2.Canny(
        gray,
        70,
        160
    )

    descriptor = np.zeros(
        (
            NORMALIZED_SIZE,
            NORMALIZED_SIZE
        ),
        dtype=np.uint8
    )

    descriptor[
        green_mask > 0
    ] = 80

    descriptor[
        internal_white > 0
    ] = 200

    descriptor[
        edges > 0
    ] = 255

    return descriptor


# ============================================================
# LOAD GRAMMARLY REFERENCES
# ============================================================

def load_grammarly_references():

    references = []

    if not os.path.isdir(
        GRAMMARLY_REFERENCE_FOLDER
    ):

        print(
            "ERROR: Grammarly reference folder not found:"
        )

        print(
            GRAMMARLY_REFERENCE_FOLDER
        )

        return references

    valid_extensions = (
        ".png",
        ".jpg",
        ".jpeg",
        ".bmp",
        ".webp"
    )

    for filename in sorted(
        os.listdir(
            GRAMMARLY_REFERENCE_FOLDER
        )
    ):

        if not filename.lower().endswith(
            valid_extensions
        ):
            continue

        path = os.path.join(
            GRAMMARLY_REFERENCE_FOLDER,
            filename
        )

        image = cv2.imread(
            path
        )

        if image is None:
            continue

        icon = extract_green_object(
            image
        )

        if icon is None:
            continue

        descriptor = create_structure_descriptor(
            icon
        )

        if descriptor is None:
            continue

        references.append(
            {
                "filename": filename,
                "descriptor": descriptor
            }
        )

    print(
        f"Grammarly references loaded: "
        f"{len(references)}"
    )

    return references


# ============================================================
# STRUCTURAL SIMILARITY
# ============================================================

def calculate_structure_similarity(
    crop,
    references
):

    icon = extract_green_object(
        crop
    )

    if icon is None:
        return 0.0, None

    candidate_descriptor = create_structure_descriptor(
        icon
    )

    if candidate_descriptor is None:
        return 0.0, None

    candidate_float = candidate_descriptor.astype(
        np.float32
    )

    best_score = 0.0
    best_reference = None

    for reference in references:

        reference_descriptor = reference[
            "descriptor"
        ].astype(
            np.float32
        )

        result = cv2.matchTemplate(
            candidate_float,
            reference_descriptor,
            cv2.TM_CCOEFF_NORMED
        )

        score = float(
            result[0][0]
        )

        if np.isnan(score):
            score = 0.0

        score = max(
            0.0,
            min(
                1.0,
                score
            )
        )

        if score > best_score:

            best_score = score

            best_reference = reference[
                "filename"
            ]

    return (
        best_score,
        best_reference
    )


# ============================================================
# INNER WHITE G MASK
# ============================================================

def create_inner_g_mask(icon):

    normalized = normalize_icon(
        icon
    )

    if normalized is None:
        return None

    hsv = cv2.cvtColor(
        normalized,
        cv2.COLOR_BGR2HSV
    )

    green = cv2.inRange(
        hsv,
        np.array(
            [30, 35, 30],
            dtype=np.uint8
        ),
        np.array(
            [105, 255, 255],
            dtype=np.uint8
        )
    )

    light = cv2.inRange(
        hsv,
        np.array(
            [0, 0, 145],
            dtype=np.uint8
        ),
        np.array(
            [179, 125, 255],
            dtype=np.uint8
        )
    )

    green_closed = cv2.morphologyEx(
        green,
        cv2.MORPH_CLOSE,
        np.ones(
            (7, 7),
            dtype=np.uint8
        )
    )

    support = cv2.dilate(
        green_closed,
        np.ones(
            (9, 9),
            dtype=np.uint8
        ),
        iterations=1
    )

    inner = cv2.bitwise_and(
        light,
        support
    )

    margin = 5

    inner[:margin, :] = 0
    inner[-margin:, :] = 0
    inner[:, :margin] = 0
    inner[:, -margin:] = 0

    inner = cv2.morphologyEx(
        inner,
        cv2.MORPH_OPEN,
        np.ones(
            (2, 2),
            dtype=np.uint8
        )
    )

    return inner


# ============================================================
# BINARY MASK SIMILARITY
# ============================================================

def binary_mask_similarity(
    candidate,
    reference
):

    if candidate is None or reference is None:
        return 0.0

    a = (
        candidate > 0
    ).astype(
        np.uint8
    )

    b = (
        reference > 0
    ).astype(
        np.uint8
    )

    if (
        np.count_nonzero(a) < 8
        or
        np.count_nonzero(b) < 8
    ):
        return 0.0

    dist_b = cv2.distanceTransform(
        1 - b,
        cv2.DIST_L2,
        3
    )

    dist_a = cv2.distanceTransform(
        1 - a,
        cv2.DIST_L2,
        3
    )

    da = float(
        np.mean(
            dist_b[a > 0]
        )
    )

    db = float(
        np.mean(
            dist_a[b > 0]
        )
    )

    chamfer = (
        0.5 *
        (da + db)
    )

    chamfer_score = float(
        np.exp(
            -chamfer / 3.0
        )
    )

    af = a.astype(
        np.float32
    )

    bf = b.astype(
        np.float32
    )

    corr = cv2.matchTemplate(
        af,
        bf,
        cv2.TM_CCOEFF_NORMED
    )

    corr_score = float(
        corr[0][0]
    )

    if np.isnan(corr_score):
        corr_score = 0.0

    corr_score = max(
        0.0,
        min(
            1.0,
            corr_score
        )
    )

    return (
        0.65 * chamfer_score
        +
        0.35 * corr_score
    )


# ============================================================
# ADD INNER-G REFERENCES
# ============================================================

def add_inner_g_references(
    references
):

    for reference in references:

        path = os.path.join(
            GRAMMARLY_REFERENCE_FOLDER,
            reference["filename"]
        )

        image = cv2.imread(
            path
        )

        if image is None:

            reference["inner_g"] = None

            continue

        icon = extract_green_object(
            image
        )

        reference["inner_g"] = create_inner_g_mask(
            icon
        )

    return references


# ============================================================
# INNER-G SIMILARITY
# ============================================================

def calculate_inner_g_similarity(
    crop,
    references
):

    icon = extract_green_object(
        crop
    )

    if icon is None:
        return 0.0, None

    candidate_mask = create_inner_g_mask(
        icon
    )

    if candidate_mask is None:
        return 0.0, None

    best_score = 0.0
    best_reference = None

    for reference in references:

        reference_mask = reference.get(
            "inner_g"
        )

        if reference_mask is None:
            continue

        score = binary_mask_similarity(
            candidate_mask,
            reference_mask
        )

        if score > best_score:

            best_score = score

            best_reference = reference[
                "filename"
            ]

    return (
        best_score,
        best_reference
    )


# ============================================================
# GEOMETRY SCORE
# ============================================================

def calculate_geometry_score(
    crop
):

    icon = extract_green_object(
        crop
    )

    if icon is None:
        return 0.0

    normalized = normalize_icon(
        icon
    )

    if normalized is None:
        return 0.0

    hsv = cv2.cvtColor(
        normalized,
        cv2.COLOR_BGR2HSV
    )

    green = cv2.inRange(
        hsv,
        np.array(
            [30, 35, 30],
            dtype=np.uint8
        ),
        np.array(
            [105, 255, 255],
            dtype=np.uint8
        )
    )

    contours, _ = cv2.findContours(
        green,
        cv2.RETR_EXTERNAL,
        cv2.CHAIN_APPROX_SIMPLE
    )

    if not contours:
        return 0.0

    contour = max(
        contours,
        key=cv2.contourArea
    )

    area = cv2.contourArea(
        contour
    )

    if area <= 0:
        return 0.0

    x, y, w, h = cv2.boundingRect(
        contour
    )

    if w <= 0 or h <= 0:
        return 0.0

    aspect = (
        min(w, h) /
        float(max(w, h))
    )

    perimeter = cv2.arcLength(
        contour,
        True
    )

    if perimeter <= 0:
        return 0.0

    circularity = (
        4.0 *
        np.pi *
        area /
        (
            perimeter *
            perimeter
        )
    )

    circularity = max(
        0.0,
        min(
            1.0,
            circularity
        )
    )

    aspect_score = max(
        0.0,
        min(
            1.0,
            (
                aspect - 0.45
            ) / 0.45
        )
    )

    circularity_score = max(
        0.0,
        min(
            1.0,
            circularity / 0.70
        )
    )

    return (
        0.65 * aspect_score
        +
        0.35 * circularity_score
    )


# ============================================================
# IOU
# ============================================================

def calculate_iou(
    detection1,
    detection2
):

    x1 = max(
        detection1["x1"],
        detection2["x1"]
    )

    y1 = max(
        detection1["y1"],
        detection2["y1"]
    )

    x2 = min(
        detection1["x2"],
        detection2["x2"]
    )

    y2 = min(
        detection1["y2"],
        detection2["y2"]
    )

    intersection_width = max(
        0,
        x2 - x1
    )

    intersection_height = max(
        0,
        y2 - y1
    )

    intersection = (
        intersection_width *
        intersection_height
    )

    area1 = (
        (
            detection1["x2"] -
            detection1["x1"]
        )
        *
        (
            detection1["y2"] -
            detection1["y1"]
        )
    )

    area2 = (
        (
            detection2["x2"] -
            detection2["x1"]
        )
        *
        (
            detection2["y2"] -
            detection2["y1"]
        )
    )

    union = (
        area1 +
        area2 -
        intersection
    )

    if union <= 0:
        return 0.0

    return intersection / float(union)


# ============================================================
# NON-MAXIMUM SUPPRESSION
# ============================================================

def non_maximum_suppression(
    detections,
    threshold=0.35
):

    if not detections:
        return []

    detections = sorted(
        detections,
        key=lambda item:
        item["final_score"],
        reverse=True
    )

    kept = []

    while detections:

        current = detections.pop(
            0
        )

        kept.append(
            current
        )

        remaining = []

        for detection in detections:

            iou = calculate_iou(
                current,
                detection
            )

            if iou < threshold:

                remaining.append(
                    detection
                )

        detections = remaining

    return kept


# ============================================================
# DETECTION CENTER
# ============================================================

def detection_center(detection):

    center_x = (
        detection["x1"] +
        detection["x2"]
    ) / 2.0

    center_y = (
        detection["y1"] +
        detection["y2"]
    ) / 2.0

    return center_x, center_y


# ============================================================
# CENTER DISTANCE
# ============================================================

def center_distance(
    detection1,
    detection2
):

    x1, y1 = detection_center(
        detection1
    )

    x2, y2 = detection_center(
        detection2
    )

    return float(
        np.sqrt(
            (
                x1 - x2
            ) ** 2
            +
            (
                y1 - y2
            ) ** 2
        )
    )


# ============================================================
# CLASSIFY CANDIDATES AT ONE SCALE
# ============================================================

def classify_candidates(
    image,
    candidates,
    model_data,
    references,
    scale=1.0
):

    classifier = model_data[
        "classifier"
    ]

    image_size = model_data.get(
        "image_size",
        (64, 64)
    )

    classes = list(
        classifier.classes_
    )

    if 1 not in classes:

        print(
            "ERROR: Grammarly class 1 not found."
        )

        return (
            [],
            0.0,
            0.0,
            0.0,
            0.0
        )

    grammarly_index = classes.index(
        1
    )

    provisional_detections = []

    highest_svm = 0.0
    highest_structure = 0.0
    highest_inner_g = 0.0
    highest_final = 0.0

    for index, (
        x,
        y,
        w,
        h
    ) in enumerate(
        candidates
    ):

        padding = max(
            MIN_PADDING,
            int(
                max(w, h) *
                CROP_PADDING_RATIO
            )
        )

        x1 = max(
            0,
            x - padding
        )

        y1 = max(
            0,
            y - padding
        )

        x2 = min(
            image.shape[1],
            x + w + padding
        )

        y2 = min(
            image.shape[0],
            y + h + padding
        )

        crop = image[
            y1:y2,
            x1:x2
        ]

        if crop.size == 0:
            continue

        # ----------------------------------------------------
        # ORIGINAL SIZE
        # ----------------------------------------------------

        original_w = w / scale
        original_h = h / scale

        is_tiny = (
            original_w <= TINY_ORIGINAL_SIZE
            and
            original_h <= TINY_ORIGINAL_SIZE
        )

        # ----------------------------------------------------
        # CLASSIFIER
        # ----------------------------------------------------

        features = extract_features(
            crop,
            image_size
        ).reshape(
            1,
            -1
        )

        try:

            probabilities = classifier.predict_proba(
                features
            )[0]

        except Exception as error:

            print(
                f"[{scale:.1f}x] "
                f"Candidate {index + 1}: "
                f"classification error: "
                f"{error}"
            )

            continue

        svm_probability = float(
            probabilities[
                grammarly_index
            ]
        )

        highest_svm = max(
            highest_svm,
            svm_probability
        )

        if (
            svm_probability
            <
            SVM_HARD_REJECT_THRESHOLD
        ):

            print(
                f"[{scale:.1f}x] "
                f"Candidate {index + 1}: "
                f"position=({x},{y}) "
                f"size={w}x{h} "
                f"SVM={svm_probability:.3f} "
                f"-> EARLY REJECT"
            )

            continue

        # ----------------------------------------------------
        # STRUCTURE
        # ----------------------------------------------------

        (
            structure_score,
            structure_reference
        ) = calculate_structure_similarity(
            crop,
            references
        )

        # ----------------------------------------------------
        # INNER G
        # ----------------------------------------------------

        (
            inner_g_score,
            inner_reference
        ) = calculate_inner_g_similarity(
            crop,
            references
        )

        # ----------------------------------------------------
        # GEOMETRY
        # ----------------------------------------------------

        geometry_score = calculate_geometry_score(
            crop
        )

        # ----------------------------------------------------
        # COLOUR
        # ----------------------------------------------------

        green_ratio = calculate_green_ratio(
            crop
        )

        blue_ratio = calculate_blue_ratio(
            crop
        )

        highest_structure = max(
            highest_structure,
            structure_score
        )

        highest_inner_g = max(
            highest_inner_g,
            inner_g_score
        )

        # ----------------------------------------------------
        # FINAL SCORE
        # ----------------------------------------------------

        final_score = (
            0.10 * svm_probability
            +
            0.25 * structure_score
            +
            0.55 * inner_g_score
            +
            0.10 * geometry_score
        )

        highest_final = max(
            highest_final,
            final_score
        )

        # ----------------------------------------------------
        # NORMAL LOGO
        # ----------------------------------------------------

        normal_pass = (
            not is_tiny
            and
            svm_probability >= SVM_THRESHOLD
            and
            structure_score >= STRUCTURE_THRESHOLD
            and
            inner_g_score >= INNER_G_THRESHOLD
            and
            final_score >= FINAL_THRESHOLD
        )

        # ----------------------------------------------------
        # TINY PROVISIONAL PASS
        #
        # IMPORTANT:
        # Passing this does NOT mean Grammarly has been
        # confirmed yet.
        #
        # It only allows the object into cross-scale
        # verification.
        # ----------------------------------------------------

        tiny_provisional_pass = (
            is_tiny
            and
            svm_probability >= TINY_SVM_THRESHOLD
            and
            structure_score >= TINY_STRUCTURE_THRESHOLD
            and
            inner_g_score >= TINY_INNER_G_THRESHOLD
            and
            geometry_score >= TINY_GEOMETRY_THRESHOLD
            and
            final_score >= TINY_FINAL_THRESHOLD
            and
            green_ratio >= TINY_GREEN_RATIO_THRESHOLD
            and
            blue_ratio < TINY_BLUE_RATIO_THRESHOLD
        )

        if normal_pass:

            decision_text = "ACCEPT NORMAL"

        elif tiny_provisional_pass:

            decision_text = "TINY PROVISIONAL"

        else:

            decision_text = "REJECT"

        detection_type = (
            "TINY"
            if is_tiny
            else "NORMAL"
        )

        print(
            f"[{scale:.1f}x] "
            f"Candidate {index + 1}: "
            f"position=({x},{y}) "
            f"size={w}x{h} "
            f"Original="
            f"{original_w:.1f}x"
            f"{original_h:.1f} "
            f"SVM={svm_probability:.3f} "
            f"Structure={structure_score:.3f} "
            f"InnerG={inner_g_score:.3f} "
            f"Geometry={geometry_score:.3f} "
            f"Green={green_ratio:.3f} "
            f"Blue={blue_ratio:.3f} "
            f"Final={final_score:.3f} "
            f"Type={detection_type} "
            f"Ref="
            f"{inner_reference or structure_reference or 'NONE'} "
            f"-> {decision_text}"
        )

        if not (
            normal_pass
            or
            tiny_provisional_pass
        ):
            continue

        # ----------------------------------------------------
        # MAP BACK TO ORIGINAL SCREENSHOT
        # ----------------------------------------------------

        original_x1 = int(
            round(
                x1 / scale
            )
        )

        original_y1 = int(
            round(
                y1 / scale
            )
        )

        original_x2 = int(
            round(
                x2 / scale
            )
        )

        original_y2 = int(
            round(
                y2 / scale
            )
        )

        provisional_detections.append(
            {
                "x1": original_x1,
                "y1": original_y1,
                "x2": original_x2,
                "y2": original_y2,
                "svm": svm_probability,
                "structure": structure_score,
                "inner_g": inner_g_score,
                "geometry": geometry_score,
                "green_ratio": green_ratio,
                "blue_ratio": blue_ratio,
                "final_score": final_score,
                "reference": (
                    inner_reference
                    or
                    structure_reference
                ),
                "scale": scale,
                "tiny": is_tiny,
                "normal_confirmed": normal_pass
            }
        )

    return (
        provisional_detections,
        highest_svm,
        highest_structure,
        highest_inner_g,
        highest_final
    )


# ============================================================
# CLUSTER TINY DETECTIONS ACROSS SCALES
# ============================================================

def cluster_tiny_detections(
    tiny_detections
):

    if not tiny_detections:
        return []

    detections = sorted(
        tiny_detections,
        key=lambda item:
        item["final_score"],
        reverse=True
    )

    clusters = []

    for detection in detections:

        matched_cluster = None

        for cluster in clusters:

            # Compare with the strongest member of cluster.
            representative = max(
                cluster,
                key=lambda item:
                item["final_score"]
            )

            distance = center_distance(
                detection,
                representative
            )

            iou = calculate_iou(
                detection,
                representative
            )

            # Same tiny object if centers are very close,
            # or boxes overlap sufficiently.
            if (
                distance <= TINY_CLUSTER_CENTER_DISTANCE
                or
                iou >= 0.15
            ):

                matched_cluster = cluster
                break

        if matched_cluster is None:

            clusters.append(
                [detection]
            )

        else:

            matched_cluster.append(
                detection
            )

    return clusters


# ============================================================
# VERIFY TINY DETECTIONS ACROSS SCALES
# ============================================================

def verify_tiny_detections(
    tiny_detections
):

    if not tiny_detections:

        print(
            "No provisional tiny detections to verify."
        )

        return []

    print()

    print(
        "========================================"
    )

    print(
        "       TINY CROSS-SCALE VERIFICATION"
    )

    print(
        "========================================"
    )

    clusters = cluster_tiny_detections(
        tiny_detections
    )

    verified = []

    print(
        f"Tiny clusters found : {len(clusters)}"
    )

    print()

    for cluster_index, cluster in enumerate(
        clusters,
        start=1
    ):

        unique_scales = sorted(
            set(
                detection["scale"]
                for detection in cluster
            )
        )

        strongest = max(
            cluster,
            key=lambda item:
            item["final_score"]
        )

        best_svm = max(
            item["svm"]
            for item in cluster
        )

        best_structure = max(
            item["structure"]
            for item in cluster
        )

        best_inner_g = max(
            item["inner_g"]
            for item in cluster
        )

        best_final = max(
            item["final_score"]
            for item in cluster
        )

        average_structure = float(
            np.mean(
                [
                    item["structure"]
                    for item in cluster
                ]
            )
        )

        average_inner_g = float(
            np.mean(
                [
                    item["inner_g"]
                    for item in cluster
                ]
            )
        )

        average_final = float(
            np.mean(
                [
                    item["final_score"]
                    for item in cluster
                ]
            )
        )

        scale_confirmation = (
            len(unique_scales)
            >=
            TINY_MIN_SCALE_CONFIRMATIONS
        )

        strong_evidence = (
            best_svm >= TINY_STRONG_SVM
            and
            best_structure >= TINY_STRONG_STRUCTURE
            and
            best_inner_g >= TINY_STRONG_INNER_G
            and
            best_final >= TINY_STRONG_FINAL
        )

        average_evidence = (
            average_structure
            >=
            TINY_STRUCTURE_THRESHOLD
            and
            average_inner_g
            >=
            TINY_INNER_G_THRESHOLD
            and
            average_final
            >=
            TINY_FINAL_THRESHOLD
        )

        accepted = (
            scale_confirmation
            and
            strong_evidence
            and
            average_evidence
        )

        print(
            f"Cluster {cluster_index}:"
        )

        print(
            f"  detections       : "
            f"{len(cluster)}"
        )

        print(
            f"  scales           : "
            f"{', '.join(f'{s:.1f}x' for s in unique_scales)}"
        )

        print(
            f"  scale count      : "
            f"{len(unique_scales)}"
        )

        print(
            f"  best SVM         : "
            f"{best_svm:.3f}"
        )

        print(
            f"  best Structure   : "
            f"{best_structure:.3f}"
        )

        print(
            f"  best InnerG      : "
            f"{best_inner_g:.3f}"
        )

        print(
            f"  best Final       : "
            f"{best_final:.3f}"
        )

        print(
            f"  avg Structure    : "
            f"{average_structure:.3f}"
        )

        print(
            f"  avg InnerG       : "
            f"{average_inner_g:.3f}"
        )

        print(
            f"  avg Final        : "
            f"{average_final:.3f}"
        )

        print(
            f"  scale confirmed  : "
            f"{scale_confirmation}"
        )

        print(
            f"  strong evidence  : "
            f"{strong_evidence}"
        )

        print(
            f"  average evidence : "
            f"{average_evidence}"
        )

        print(
            f"  RESULT           : "
            f"{'VERIFIED GRAMMARLY' if accepted else 'REJECTED'}"
        )

        print()

        if not accepted:
            continue

        # Use strongest detection as final representative.
        final_detection = strongest.copy()

        final_detection[
            "scale_confirmations"
        ] = len(unique_scales)

        final_detection[
            "confirmed_scales"
        ] = unique_scales

        final_detection[
            "cluster_size"
        ] = len(cluster)

        final_detection[
            "average_structure"
        ] = average_structure

        final_detection[
            "average_inner_g"
        ] = average_inner_g

        final_detection[
            "average_final"
        ] = average_final

        verified.append(
            final_detection
        )

    return verified


# ============================================================
# DRAW FINAL DETECTIONS
# ============================================================

def draw_detections(
    image,
    detections
):

    output = image.copy()

    for detection in detections:

        x1 = detection["x1"]
        y1 = detection["y1"]
        x2 = detection["x2"]
        y2 = detection["y2"]

        final_score = detection[
            "final_score"
        ]

        if detection.get(
            "tiny",
            False
        ):

            display_padding = 4

            x1 = max(
                0,
                x1 - display_padding
            )

            y1 = max(
                0,
                y1 - display_padding
            )

            x2 = min(
                image.shape[1] - 1,
                x2 + display_padding
            )

            y2 = min(
                image.shape[0] - 1,
                y2 + display_padding
            )

        cv2.rectangle(
            output,
            (x1, y1),
            (x2, y2),
            (0, 0, 255),
            3
        )

        if detection.get(
            "tiny",
            False
        ):

            confirmations = detection.get(
                "scale_confirmations",
                1
            )

            label = (
                f"GRAMMARLY "
                f"{final_score:.2f} "
                f"TINY "
                f"{confirmations}S"
            )

        else:

            label = (
                f"GRAMMARLY "
                f"{final_score:.2f}"
            )

        cv2.putText(
            output,
            label,
            (
                x1,
                max(
                    20,
                    y1 - 8
                )
            ),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.50,
            (0, 0, 255),
            2
        )

    return output


# ============================================================
# WEBSITE REGION DEBUG IMAGE
# ============================================================

def draw_website_region(
    image,
    website_top,
    website_bottom
):

    output = image.copy()

    width = image.shape[1]

    cv2.line(
        output,
        (0, website_top),
        (width, website_top),
        (255, 0, 0),
        2
    )

    cv2.line(
        output,
        (0, website_bottom),
        (width, website_bottom),
        (255, 0, 0),
        2
    )

    cv2.putText(
        output,
        "WEBSITE DETECTION AREA",
        (
            20,
            website_top + 30
        ),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.7,
        (255, 0, 0),
        2
    )

    return output


# ============================================================
# MAIN
# ============================================================

def main():

    if len(sys.argv) < 2:

        print()

        print(
            "Usage:"
        )

        print(
            "python detect_grammarly.py "
            "<screenshot>"
        )

        return

    screenshot_path = sys.argv[1]

    if not os.path.isfile(
        screenshot_path
    ):

        print(
            f"ERROR: File not found: "
            f"{screenshot_path}"
        )

        return

    image = cv2.imread(
        screenshot_path
    )

    if image is None:

        print(
            f"ERROR: Could not read: "
            f"{screenshot_path}"
        )

        return

    print()

    print(
        "========================================"
    )

    print(
        "       GRAMMARLY LOGO DETECTOR"
    )

    print(
        "========================================"
    )

    print(
        f"Screenshot          : "
        f"{screenshot_path}"
    )

    print(
        f"Resolution          : "
        f"{image.shape[1]} x "
        f"{image.shape[0]}"
    )

    print(
        f"SVM threshold       : "
        f"{SVM_THRESHOLD}"
    )

    print(
        f"Structure threshold : "
        f"{STRUCTURE_THRESHOLD}"
    )

    print(
        f"Inner-G threshold   : "
        f"{INNER_G_THRESHOLD}"
    )

    print(
        f"Final threshold     : "
        f"{FINAL_THRESHOLD}"
    )

    print(
        f"Tiny confirmations  : "
        f"{TINY_MIN_SCALE_CONFIRMATIONS} scales"
    )

    print(
        "Detection scales    : "
        +
        ", ".join(
            f"{scale:.1f}x"
            for scale in DETECTION_SCALES
        )
    )

    print(
        f"Minimum candidate   : "
        f"{MIN_SIZE}px"
    )

    print(
        f"Website region      : "
        f"{int(WEBSITE_TOP_PERCENT * 100)}%"
        f" - "
        f"{int(WEBSITE_BOTTOM_PERCENT * 100)}%"
    )

    print(
        "Website-specific rules : NONE"
    )

    print()

    # ========================================================
    # LOAD MODEL
    # ========================================================

    model_data = load_model()

    if model_data is None:
        return

    # ========================================================
    # LOAD REFERENCES
    # ========================================================

    references = load_grammarly_references()

    references = add_inner_g_references(
        references
    )

    if not references:

        print()

        print(
            "ERROR: No Grammarly "
            "reference images were loaded."
        )

        print(
            "Check:"
        )

        print(
            GRAMMARLY_REFERENCE_FOLDER
        )

        return

    # ========================================================
    # ORIGINAL WEBSITE REGION
    # ========================================================

    original_height = image.shape[0]

    website_top = int(
        original_height *
        WEBSITE_TOP_PERCENT
    )

    website_bottom = int(
        original_height *
        WEBSITE_BOTTOM_PERCENT
    )

    # ========================================================
    # MULTI-SCALE SCANNING
    # ========================================================

    print()

    print(
        "========================================"
    )

    print(
        "          MULTI-SCALE SCANNING"
    )

    print(
        "========================================"
    )

    print()

    normal_detections = []
    tiny_provisional_detections = []

    highest_svm = 0.0
    highest_structure = 0.0
    highest_inner_g = 0.0
    highest_final = 0.0

    candidate_mask = None

    for scale in DETECTION_SCALES:

        print(
            f"Scanning at "
            f"{scale:.1f}x..."
        )

        if scale == 1.0:

            scaled_image = image.copy()

        else:

            scaled_image = cv2.resize(
                image,
                None,
                fx=scale,
                fy=scale,
                interpolation=cv2.INTER_CUBIC
            )

        (
            candidates,
            current_mask,
            scaled_website_top,
            scaled_website_bottom
        ) = find_candidates(
            scaled_image,
            apply_website_region=True
        )

        if (
            scale == 1.0
            and
            candidate_mask is None
        ):

            candidate_mask = current_mask.copy()

        print(
            f"Candidates at "
            f"{scale:.1f}x: "
            f"{len(candidates)}"
        )

        (
            scale_detections,
            scale_svm,
            scale_structure,
            scale_inner_g,
            scale_final
        ) = classify_candidates(
            scaled_image,
            candidates,
            model_data,
            references,
            scale=scale
        )

        scale_normal = [
            detection
            for detection in scale_detections
            if not detection["tiny"]
        ]

        scale_tiny = [
            detection
            for detection in scale_detections
            if detection["tiny"]
        ]

        normal_detections.extend(
            scale_normal
        )

        tiny_provisional_detections.extend(
            scale_tiny
        )

        highest_svm = max(
            highest_svm,
            scale_svm
        )

        highest_structure = max(
            highest_structure,
            scale_structure
        )

        highest_inner_g = max(
            highest_inner_g,
            scale_inner_g
        )

        highest_final = max(
            highest_final,
            scale_final
        )

        print(
            f"Normal accepted at "
            f"{scale:.1f}x: "
            f"{len(scale_normal)}"
        )

        print(
            f"Tiny provisional at "
            f"{scale:.1f}x: "
            f"{len(scale_tiny)}"
        )

        print()

    # ========================================================
    # VERIFY TINY DETECTIONS ACROSS SCALES
    # ========================================================

    verified_tiny = verify_tiny_detections(
        tiny_provisional_detections
    )

    # ========================================================
    # NORMAL NMS
    # ========================================================

    normal_detections = non_maximum_suppression(
        normal_detections,
        threshold=0.35
    )

    # Tiny objects have already been grouped across scales.
    verified_tiny = non_maximum_suppression(
        verified_tiny,
        threshold=0.25
    )

    all_verified = (
        normal_detections
        +
        verified_tiny
    )

    detections = non_maximum_suppression(
        all_verified,
        threshold=0.35
    )

    print(
        "========================================"
    )

    print(
        "        VERIFICATION SUMMARY"
    )

    print(
        "========================================"
    )

    print(
        f"Normal detections       : "
        f"{len(normal_detections)}"
    )

    print(
        f"Tiny provisional        : "
        f"{len(tiny_provisional_detections)}"
    )

    print(
        f"Tiny verified           : "
        f"{len(verified_tiny)}"
    )

    print(
        f"Final detections        : "
        f"{len(detections)}"
    )

    # ========================================================
    # DRAW
    # ========================================================

    output = draw_detections(
        image,
        detections
    )

    # ========================================================
    # FINAL RESULT
    # ========================================================

    print()

    print(
        "========================================"
    )

    print(
        "              FINAL RESULT"
    )

    print(
        "========================================"
    )

    if detections:

        print(
            "STATUS : GRAMMARLY LOGO DETECTED"
        )

        print(
            "POSSIBLE GRAMMARLY PRESENCE : YES"
        )

        print(
            "PROCTORING FLAG : TRUE"
        )

    else:

        print(
            "STATUS : NO GRAMMARLY LOGO DETECTED"
        )

        print(
            "POSSIBLE GRAMMARLY PRESENCE : NO"
        )

        print(
            "PROCTORING FLAG : FALSE"
        )

    print()

    print(
        f"Verified Grammarly regions : "
        f"{len(detections)}"
    )

    print(
        f"Highest SVM probability    : "
        f"{highest_svm:.3f}"
    )

    print(
        f"Highest structure score    : "
        f"{highest_structure:.3f}"
    )

    print(
        f"Highest inner-G score      : "
        f"{highest_inner_g:.3f}"
    )

    print(
        f"Highest final score        : "
        f"{highest_final:.3f}"
    )

    # ========================================================
    # ACCEPTED DETECTION DETAILS
    # ========================================================

    if detections:

        print()

        print(
            "Accepted detections:"
        )

        for index, detection in enumerate(
            detections,
            start=1
        ):

            print(
                f"{index}. "
                f"position="
                f"({detection['x1']},"
                f"{detection['y1']})-"
                f"({detection['x2']},"
                f"{detection['y2']}) "
                f"Scale="
                f"{detection['scale']:.1f}x "
                f"SVM="
                f"{detection['svm']:.3f} "
                f"Structure="
                f"{detection['structure']:.3f} "
                f"InnerG="
                f"{detection['inner_g']:.3f} "
                f"Green="
                f"{detection['green_ratio']:.3f} "
                f"Blue="
                f"{detection['blue_ratio']:.3f} "
                f"Final="
                f"{detection['final_score']:.3f} "
                f"Tiny="
                f"{detection['tiny']}"
            )

            if detection.get(
                "tiny",
                False
            ):

                print(
                    f"   Cross-scale confirmations: "
                    f"{detection.get('scale_confirmations', 1)}"
                )

                print(
                    f"   Confirmed scales: "
                    +
                    ", ".join(
                        f"{scale:.1f}x"
                        for scale
                        in detection.get(
                            "confirmed_scales",
                            []
                        )
                    )
                )

    # ========================================================
    # SAVE FILES
    # ========================================================

    cv2.imwrite(
        "grammarly_result.png",
        output
    )

    if candidate_mask is not None:

        cv2.imwrite(
            "candidate_mask.png",
            candidate_mask
        )

    website_debug = draw_website_region(
        image,
        website_top,
        website_bottom
    )

    cv2.imwrite(
        "website_region.png",
        website_debug
    )

    print()

    print(
        "Result saved   : "
        "grammarly_result.png"
    )

    print(
        "Candidate mask : "
        "candidate_mask.png"
    )

    print(
        "Website region : "
        "website_region.png"
    )

    print(
        "========================================"
    )


# ============================================================
# ENTRY POINT
# ============================================================

if __name__ == "__main__":
    main()
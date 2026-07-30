# Grammarly Logo Detection for Online Proctoring

## Overview

Grammarly Logo Detection for Online Proctoring is a computer vision based proof-of-concept (POC) developed to detect the presence of the Grammarly browser extension icon in screenshots. The system is intended to assist online proctoring applications by identifying whether Grammarly is active during an online examination.

Instead of relying solely on template matching or deep learning, this project uses a hybrid approach that combines classical image processing, machine learning, structural verification, and multi-scale analysis to improve detection accuracy while reducing false positives.

The detector processes a screenshot, extracts potential Grammarly logo candidates, evaluates them using multiple verification stages, and reports whether the Grammarly logo is present.

---

# Features

- Detects Grammarly logo from browser screenshots
- Multi-scale logo detection for different zoom levels
- Green color based candidate extraction
- HOG (Histogram of Oriented Gradients) feature extraction
- Support Vector Machine (SVM) based classification
- Structural similarity verification
- Inner "G" pattern verification
- Tiny logo cross-scale verification
- Non-Maximum Suppression (NMS)
- Bounding box visualization for detected logos

---

# Technologies Used

- Python
- OpenCV
- NumPy
- Scikit-image
- Scikit-learn
- Ultralytics YOLO
- Joblib
- Pillow

---

# Project Structure

```
GRAMMERLY_DETECTION/
│
├── annotations/                     # Annotation files
├── classifier_dataset/              # Grammarly reference dataset
├── dataset/                         # Training dataset
├── runs/                            # YOLO training results
├── sample_images/                   # Sample screenshots
│
├── augment_grammarly.py             # Dataset augmentation
├── collect_candidates.py            # Candidate extraction
├── detect_grammarly.py              # Main detection program
├── train_classifier.py              # SVM classifier training
├── grammarly_classifier.pkl         # Trained classifier
├── yolo11n.pt                       # YOLO model
├── data.yaml                        # Dataset configuration
├── requirements.txt
├── README.md
└── .gitignore
```

---

# Detection Pipeline

The complete detection pipeline is shown below.

```
Browser Screenshot
        │
        ▼
Website Region Selection
        │
        ▼
Green Candidate Extraction
        │
        ▼
Contour Detection
        │
        ▼
Multi-Scale Candidate Generation
        │
        ▼
HOG Feature Extraction
        │
        ▼
SVM Classification
        │
        ▼
Structural Similarity Verification
        │
        ▼
Inner "G" Verification
        │
        ▼
Tiny Logo Cross-Scale Verification
        │
        ▼
Non-Maximum Suppression
        │
        ▼
Final Grammarly Detection
```

---

# Working Principle

The detector operates in multiple stages.

### 1. Screenshot Input

The user provides a browser screenshot for analysis.

---

### 2. Website Region Selection

Only the browser content region is analysed while ignoring unnecessary screen areas.

---

### 3. Green Candidate Extraction

Since the Grammarly logo contains a characteristic green color, HSV color thresholding is used to extract green regions.

---

### 4. Candidate Filtering

Contours are extracted from the binary mask.

Candidates are filtered using:

- Minimum size
- Maximum size
- Aspect ratio
- Fill ratio

This significantly reduces unnecessary regions.

---

### 5. Multi-Scale Detection

Each screenshot is scanned at multiple scales.

Current scales:

- 1x
- 2x
- 3x
- 4x

This improves detection of small Grammarly icons.

---

### 6. HOG Feature Extraction

Histogram of Oriented Gradients (HOG) features are extracted from every candidate.

These features describe the shape and edge information of the candidate region.

---

### 7. SVM Classification

The extracted HOG features are passed to a trained Support Vector Machine classifier.

The classifier predicts the probability of the candidate belonging to the Grammarly class.

---

### 8. Structural Similarity Verification

Candidates passing the classifier are compared against reference Grammarly icons using structural descriptors.

This stage helps reject visually similar icons.

---

### 9. Inner "G" Verification

The detector verifies the internal white "G" pattern present inside the Grammarly logo.

This significantly reduces false detections.

---

### 10. Tiny Logo Verification

Small Grammarly icons are validated across multiple image scales.

A tiny logo is accepted only if it is consistently detected at multiple scales.

---

### 11. Non-Maximum Suppression

Overlapping detections are merged using Non-Maximum Suppression (NMS).

---

### 12. Final Result

The detector outputs:

- Grammarly Detected / Not Detected
- Detection confidence
- Verification scores
- Bounding box

---

# Installation

## Prerequisites

Before running the project, install:

- Python 3.11 or later
- Git (optional)

---

## Clone Repository

```bash
git clone <repository-url>
cd GRAMMERLY_DETECTION
```

or download the ZIP file.

---

## Create Virtual Environment

```bash
python -m venv venv
```

---

## Activate Environment

### Windows PowerShell

```powershell
.\venv\Scripts\Activate.ps1
```

### Windows Command Prompt

```cmd
venv\Scripts\activate
```

---

## Install Dependencies

```bash
pip install -r requirements.txt
```

---

# How to Run

Run the detector using:

```bash
python detect_grammarly.py <image_path>
```

Example:

```bash
python detect_grammarly.py sample_images/test18.png
```

Another example:

```bash
python detect_grammarly.py google_docs_test.png
```

---

# Output

The detector displays:

- Screenshot information
- Candidate statistics
- SVM probability
- Structural similarity score
- Inner-G similarity score
- Final confidence score
- Grammarly detection status

If Grammarly is detected, the detected logo is highlighted using a red bounding box.

---

# Training the Classifier

To retrain the classifier:

```bash
python train_classifier.py
```

The trained model is stored as:

```
grammarly_classifier.pkl
```

---

# Candidate Extraction

Generate candidate logo regions:

```bash
python collect_candidates.py
```

---

# Dataset Augmentation

Generate augmented Grammarly samples:

```bash
python augment_grammarly.py
```

---

# Sample Images

Example screenshots are provided inside:

```
sample_images/
```

These screenshots can be used for testing the detector.

---

# Limitations

- Extremely small Grammarly logos may not always be detected.
- Detection accuracy depends on screenshot quality.
- The detector is designed specifically for Grammarly logo detection.
- Additional training images may improve robustness for unseen logo variations.

---

# Future Improvements

- Real-time screen monitoring
- Browser extension integration
- Video frame detection
- Deep learning based logo detection
- Detection of additional writing assistant tools
- Improved tiny logo recognition

---

# Author

Developed as an internship proof-of-concept project for Grammarly logo detection in online proctoring systems.
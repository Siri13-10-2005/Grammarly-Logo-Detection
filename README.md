# Grammarly Logo Detection for Online Proctoring

## Overview

Grammarly Logo Detection for Online Proctoring is a computer vision-based proof-of-concept (POC) developed to detect the presence of the Grammarly browser extension icon in browser screenshots. The system is designed to assist online proctoring applications by identifying whether Grammarly is active during an online examination.

Instead of relying solely on template matching or deep learning, this project combines classical image processing, machine learning, and multiple verification techniques to improve detection accuracy while minimizing false positives.

The detector processes a browser screenshot, extracts potential Grammarly logo candidates, verifies them through multiple stages, and reports whether Grammarly is detected.

---

## Objective

The objective of this proof-of-concept is to detect the Grammarly browser extension icon from browser screenshots for use in online examination proctoring systems. The detector combines classical computer vision techniques with machine learning-based verification to improve detection accuracy while reducing false positives.

---

## Features

- Detects Grammarly logo from browser screenshots
- Multi-scale logo detection
- Green color-based candidate extraction
- HOG (Histogram of Oriented Gradients) feature extraction
- Support Vector Machine (SVM) classifier
- Structural similarity verification
- Inner "G" pattern verification
- Tiny logo cross-scale verification
- Non-Maximum Suppression (NMS)
- Bounding box visualization

---

## Technologies Used

### Programming Language

- Python

### Computer Vision & Machine Learning

- OpenCV
- NumPy
- Scikit-image
- Scikit-learn
- Ultralytics YOLO
- Joblib
- Pillow

### Development Tools

- Git
- GitHub

---

## Project Structure

```text
Grammarly-Logo-Detection/
│
├── annotations/
├── classifier_dataset/
│   ├── grammarly/
│   ├── grammarly_augmented/
│   └── not_grammarly/
│
├── dataset/
│   ├── images/
│   └── labels/
│
├── runs/
├── sample_images/
│
├── augment_grammarly.py
├── collect_candidates.py
├── detect_grammarly.py
├── train_classifier.py
├── grammarly_classifier.pkl
├── yolo11n.pt
├── data.yaml
├── requirements.txt
├── README.md
└── .gitignore
```

---

## Detection Pipeline

```text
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

## Working Principle

### 1. Screenshot Input

The detector accepts a browser screenshot for analysis.

---

### 2. Website Region Selection

Only the browser content area is analyzed while unnecessary regions are ignored.

---

### 3. Green Candidate Extraction

The Grammarly logo contains a distinctive green color. HSV color thresholding is used to identify potential candidate regions.

---

### 4. Candidate Filtering

Contours are extracted from the binary mask.

Candidates are filtered based on:

- Size
- Aspect Ratio
- Fill Ratio

This reduces the number of false candidate regions.

---

### 5. Multi-Scale Detection

The detector evaluates candidates across multiple image scales to improve the detection of small Grammarly icons.

---

### 6. HOG Feature Extraction

Histogram of Oriented Gradients (HOG) features are extracted from each candidate to describe its shape.

---

### 7. SVM Classification

The trained Support Vector Machine classifier predicts whether a candidate resembles the Grammarly logo.

---

### 8. Structural Similarity Verification

Candidates are compared against reference Grammarly icons to validate their overall structure.

---

### 9. Inner "G" Verification

The detector verifies the characteristic white "G" pattern inside the Grammarly logo.

---

### 10. Tiny Logo Verification

Small logo detections are validated across multiple image scales to reduce false positives.

---

### 11. Non-Maximum Suppression

Overlapping detections are merged into a single final detection.

---

### 12. Final Output

The detector reports:

- Grammarly Detected / Not Detected
- Confidence Score
- SVM Probability
- Structural Similarity Score
- Inner "G" Verification Score
- Bounding Box Coordinates

---

## Prerequisites

Before running the project, ensure the following software is installed:

- Python 3.11 or later
- Git (optional)

Verify the installation:

```bash
python --version
```

---

## Installation

### 1. Clone the Repository

```bash
git clone https://github.com/Siri13-10-2005/Grammarly-Logo-Detection.git
cd Grammarly-Logo-Detection
```

Alternatively, download the ZIP file from GitHub and extract it.

---

### 2. Create a Virtual Environment

```bash
python -m venv venv
```

---

### 3. Activate the Virtual Environment

#### Windows PowerShell

```powershell
.\venv\Scripts\Activate.ps1
```

#### Windows Command Prompt

```cmd
venv\Scripts\activate
```

#### Linux/macOS

```bash
source venv/bin/activate
```

---

### 4. Install Dependencies

```bash
pip install -r requirements.txt
```

---

## Running the Detector

Run the detector using:

```bash
python detect_grammarly.py <image_path>
```

### Example

```bash
python detect_grammarly.py sample_images/test10.png
```

or

```bash
python detect_grammarly.py sample_images/google_docs_test.png
```

The detector analyzes the screenshot, displays the processed image with detected Grammarly logo regions highlighted using bounding boxes, and prints the detection results in the console.

---

## Output

The detector provides:

- Grammarly Detection Status
- SVM Probability
- Structural Similarity Score
- Inner "G" Verification Score
- Final Confidence Score
- Bounding Box Coordinates

When Grammarly is detected, the logo is highlighted using a red bounding box.

---

## Training the Classifier

To retrain the classifier:

```bash
python train_classifier.py
```

The trained classifier is saved as:

```text
grammarly_classifier.pkl
```

---

## Candidate Extraction

Generate candidate logo regions using:

```bash
python collect_candidates.py
```

---

## Dataset Augmentation

Generate augmented Grammarly samples:

```bash
python augment_grammarly.py
```

---

## Sample Images

Example screenshots are available in:

```text
sample_images/
```

These images can be used to test the detector.

---

## Requirements

Install all required Python packages:

```bash
pip install -r requirements.txt
```

---

## Limitations

- Extremely small Grammarly logos may not always be detected.
- Detection accuracy depends on screenshot quality.
- Designed specifically for Grammarly logo detection.
- Additional training images may improve robustness for unseen logo variations.

---

## Future Improvements

- Real-time screen monitoring
- Browser extension integration
- Video frame detection
- Deep learning-based logo detection
- Detection of additional writing assistant tools
- Improved tiny logo recognition

---

## License

This project was developed for educational and internship purposes.

---

## Author

**Siri A.K.**

Developed as an internship proof-of-concept project for Grammarly logo detection in online proctoring systems.

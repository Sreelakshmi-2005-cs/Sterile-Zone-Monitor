# Sterile-Zone Monitor
### AI-Based Sterile Zone and Clinical PPE Compliance Monitoring System

## 1. Project Overview

Sterile-Zone Monitor is an AI-based Personal Protective Equipment (PPE) compliance monitoring system developed using Python, TensorFlow and OpenCV.

The system is designed to monitor PPE usage in sterile and clinical environments by analysing individuals through webcam, video or image input. It combines a trained deep learning model for face-mask classification with OpenCV Haar Cascade classifiers for facial-region and eyewear detection.

The system automatically evaluates PPE compliance, displays visual alerts, calculates live compliance statistics and records detected violations in a CSV audit log.

## 2. Objectives

- Automate face-mask compliance monitoring.
- Identify individuals not wearing face masks.
- Detect potential improper mask fitting.
- Check for secondary eyewear using OpenCV-based detection.
- Classify PPE compliance into different categories.
- Provide real-time monitoring and visual alerts.
- Maintain CSV-based records of detected violations.

## 3. Key Features

### Face Detection
Uses OpenCV Haar Cascade frontal-face detection to identify faces in input frames.

### Face Mask Classification
Uses a trained MobileNetV2-based convolutional neural network (CNN) with a sigmoid output layer to classify whether a face mask is present.

### Improper Mask-Fit Detection
Analyses the lower facial region using an OpenCV Haar Cascade smile detector to identify potential exposed mouth or chin regions.

### Secondary PPE Detection
Uses the OpenCV `haarcascade_eye_tree_eyeglasses.xml` classifier to identify eyewear in the upper facial region.

### PPE Compliance Classification
The system identifies four compliance states:

| Classification | Description |
|---|---|
| COMPLIANT (MASK + EYEWEAR) | Mask detected and eyewear detected |
| NON-COMPLIANT (NO MASK) | Face mask not detected |
| IMPROPER MASK FIT | Potentially exposed mouth or chin region |
| MISSING SECONDARY PPE | Mask detected but eyewear not detected |

### Real-Time Monitoring
Displays:
- Face bounding boxes.
- Colour-coded compliance labels.
- Mask confidence percentage.
- Live FPS (Frames Per Second).
- Overall compliance percentage.
- Violation warning banner.

### Violation Logging
Automatically records detected violations in a CSV file with timestamps and relevant monitoring information.

### Anti-Flicker Violation Detection
Uses a 15-consecutive-violation-frame threshold before recording a violation, reducing repeated logging caused by brief detection fluctuations.

## 4. Technologies Used

| Technology | Application |
|---|---|
| Python | Application development |
| TensorFlow | Deep learning framework |
| Keras | Model training and inference |
| MobileNetV2 | Transfer learning for mask classification |
| OpenCV | Image processing and Haar Cascade detection |
| NumPy | Numerical operations |
| CSV | Violation and audit logging |

## 5. System Workflow

1. **Input Acquisition:** Captures frames from a webcam or reads an image/video file.
2. **Face Detection:** Identifies faces using Haar Cascade classification.
3. **Preprocessing:** Extracts face regions, resizes them to 224 × 224 pixels and normalizes pixel values.
4. **Mask Classification:** Passes the preprocessed face through the trained MobileNetV2-based model.
5. **Facial Region Analysis:** Checks the lower facial region for potential exposed mouth or chin features.
6. **Secondary PPE Detection:** Analyses the upper facial region for eyewear.
7. **Compliance Classification:** Determines the appropriate PPE status.
8. **Visual Monitoring:** Displays bounding boxes, compliance labels, FPS and compliance rate.
9. **Violation Logging:** Records qualifying violations in a CSV audit file.

## 6. Project Structure

```text
Sterile-Zone-Monitor/
│
├── face_mask_detection.py
│       # Face mask model training and webcam detection
│
├── ppe_compliance_monitor.py
│       # Main PPE compliance monitoring application
│
├── mask_detector.keras
│       # Trained face mask classification model
│
├── requirements.txt
│       # Python dependencies
│
├── .gitignore
│       # Excludes virtual environment and cache files
│
└── logs/
        └── violations.csv
            # Generated violation audit records
```

## 7. Installation and Setup

### Prerequisites

- Python 3.9–3.11
- Webcam (for real-time monitoring)
- Windows, Linux or macOS
- Internet connection for installing dependencies

### Step 1: Clone the Repository

```bash
git clone https://github.com/Sreelakshmi-2005-cs/Sterile-Zone-Monitor.git
```

### Step 2: Navigate to the Project Folder

```bash
cd Sterile-Zone-Monitor
```

### Step 3: Create a Virtual Environment

```bash
python -m venv venv
```

### Step 4: Activate the Virtual Environment

**Windows:**

```bash
venv\Scripts\activate
```

**Linux/macOS:**

```bash
source venv/bin/activate
```

### Step 5: Install Dependencies

```bash
pip install -r requirements.txt
```

## 8. Running the Application

The main application is `ppe_compliance_monitor.py`.

### A. Webcam-Based Monitoring

Run the following command to start monitoring through the default webcam:

```bash
python ppe_compliance_monitor.py --source 0
```

### B. Image-Based Monitoring

To analyse an individual image:

```bash
python ppe_compliance_monitor.py --source test_samples/sample.jpg
```

### C. Video-Based Monitoring

To process a video file:

```bash
python ppe_compliance_monitor.py --source test_samples/sample.mp4
```

**Note:** Place the test images and videos in the `test_samples` directory or provide the appropriate file path.

Press `q` to exit webcam or video monitoring.

## 9. Violation Logging and Audit Records

The application automatically creates a `logs` directory and generates:

```text
logs/violations.csv
```

The CSV file contains the following fields:

| Field | Description |
|---|---|
| Timestamp | Date and time of the recorded violation |
| Status | Detected PPE compliance status |
| Mask_Confidence | Mask classification confidence percentage |
| Secondary_PPE | Whether eyewear was detected |
| Source | Webcam index or input file path |

For webcam and video monitoring, violations are recorded after the system observes 15 consecutive violation frames.

In image mode, a detected violation is logged immediately.

## 10. Face Mask Model Training

The `face_mask_detection.py` script implements the face-mask classification model using MobileNetV2 transfer learning.

The training process includes:

1. Loading training and validation image datasets.
2. Applying image augmentation, including rotation, zoom, shifting, shearing and horizontal flipping.
3. Resizing images to 224 × 224 pixels.
4. Loading MobileNetV2 with ImageNet pretrained weights.
5. Freezing the pretrained base model.
6. Applying Global Average Pooling and Dropout.
7. Adding a sigmoid-based binary classification output layer.
8. Compiling the model using the Adam optimizer and binary cross-entropy loss.
9. Training for five epochs.
10. Saving the trained model as `mask_detector.keras`.

**Dataset configuration:** Before running the training script, update the `TRAIN_DIR` and `VAL_DIR` variables with the appropriate dataset directories on your computer.

The main monitoring application uses the saved model for inference and does not require retraining.

## 11. Limitations

- Eyewear detection relies on a Haar Cascade classifier and does not establish whether the detected eyewear is certified protective equipment.
- Improper mask-fit detection uses facial-region heuristics rather than a dedicated mask-fit classification model.
- Detection accuracy can be affected by lighting conditions, camera quality, face orientation and occlusion.
- The compliance percentage is calculated from processed frames, not unique individuals.
- The system is intended as an educational prototype and should not replace professional safety inspections or certified PPE verification.

## 12. Future Enhancements

- Integration of dedicated protective-eyewear detection models.
- Improved mask-fit classification.
- Multi-person tracking and individual compliance histories.
- Web-based monitoring dashboard.
- Database integration for long-term audit management.
- Advanced compliance analytics and reporting.

## 13. Author

**Sreelakshmi**

GitHub: https://github.com/Sreelakshmi-2005-cs

## 14. License

This project is developed for educational and research purposes.

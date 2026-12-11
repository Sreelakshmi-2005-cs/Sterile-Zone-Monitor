import argparse
import csv
import os
import time
from datetime import datetime

import cv2
import numpy as np
import tensorflow as tf


def parse_args():
    parser = argparse.ArgumentParser(description="Sterile-Zone & Clinical PPE Compliance Monitor")
    parser.add_argument(
        "--source",
        type=str,
        default="0",
        help="Camera index (e.g., 0) or path to an image/video file in test_samples/",
    )
    parser.add_argument(
        "--model",
        type=str,
        default="mask_detector.keras",
        help="Path to trained Keras mask detector model",
    )
    return parser.parse_args()


def ensure_csv_logger(log_path="logs/violations.csv"):
    os.makedirs(os.path.dirname(log_path), exist_ok=True)
    if not os.path.exists(log_path):
        with open(log_path, mode="w", newline="", encoding="utf-8") as f:
            writer = csv.writer(f)
            writer.writerow(["Timestamp", "Status", "Mask_Confidence", "Secondary_PPE", "Source"])
    return log_path


def log_violation(log_path, status, confidence, secondary_ppe, source):
    with open(log_path, mode="a", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow([
            datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
            status,
            f"{confidence:.2f}",
            secondary_ppe,
            source,
        ])


def analyze_ppe_state(face_bgr, mask_pred, mouth_cascade, eye_glasses_cascade):
    """
    Combines your trained MobileNetV2 mask classifier with OpenCV sub-region checks:
    - mask_pred < 0.5 => Mask detected (from your original sigmoid output)
    - Exposed mouth/chin check => Detects mask pulled below nose/chin (IMPROPER FIT)
    - Eye/glasses cascade check => Detects secondary eyewear PPE (COMPLIANT vs MISSING SECONDARY)
    """
    h, w = face_bgr.shape[:2]
    gray_face = cv2.cvtColor(face_bgr, cv2.COLOR_BGR2GRAY)

    has_mask_signal = mask_pred < 0.5
    mask_conf = (1.0 - mask_pred) * 100.0 if has_mask_signal else mask_pred * 100.0

    # Check lower half of face for exposed mouth/nostril contours
    lower_face = gray_face[int(h * 0.45):h, :]
    exposed_mouth = mouth_cascade.detectMultiScale(lower_face, scaleFactor=1.3, minNeighbors=10)

    # Check upper half of face for eyeglasses / protective eyewear frames
    upper_face = gray_face[0:int(h * 0.55), :]
    eyewear = eye_glasses_cascade.detectMultiScale(upper_face, scaleFactor=1.1, minNeighbors=5)
    has_eyewear = len(eyewear) > 0

    if not has_mask_signal:
        return "NON-COMPLIANT (NO MASK)", mask_conf, has_eyewear, (0, 0, 255)

    # Mask is present, verify proper coverage vs pulled-down mask
    if len(exposed_mouth) > 0 and mask_pred > 0.18:
        return "IMPROPER MASK FIT", mask_conf, has_eyewear, (0, 140, 255)

    if has_eyewear:
        return "COMPLIANT (MASK + EYEWEAR)", mask_conf, True, (0, 220, 0)

    return "MISSING SECONDARY PPE", mask_conf, False, (0, 215, 255)


def process_frame(frame, model, face_cascade, mouth_cascade, eye_glasses_cascade):
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    faces = face_cascade.detectMultiScale(gray, scaleFactor=1.1, minNeighbors=5, minSize=(60, 60))

    frame_status = "NO PERSON"
    frame_conf = 0.0
    frame_secondary = False

    for (x, y, w, h) in faces:
        face_roi = frame[y:y + h, x:x + w]
        face_resized = cv2.resize(face_roi, (224, 224))
        face_input = np.expand_dims(face_resized.astype("float32") / 255.0, axis=0)

        pred = float(model.predict(face_input, verbose=0)[0][0])
        status, conf, has_eyewear, color = analyze_ppe_state(
            face_roi, pred, mouth_cascade, eye_glasses_cascade
        )

        frame_status = status
        frame_conf = conf
        frame_secondary = has_eyewear

        label_text = f"{status} ({conf:.1f}%)"
        cv2.rectangle(frame, (x, y), (x + w, y + h), color, 2)
        cv2.rectangle(frame, (x, max(0, y - 28)), (x + max(w, 260), y), color, -1)
        cv2.putText(
            frame,
            label_text,
            (x + 5, max(18, y - 8)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.55,
            (0, 0, 0) if color == (0, 215, 255) else (255, 255, 255),
            2,
        )

    return frame, frame_status, frame_conf, frame_secondary


def main():
    args = parse_args()
    log_path = ensure_csv_logger()

    print(f"[INFO] Loading model: {args.model}")
    model = tf.keras.models.load_model(args.model)

    face_cascade = cv2.CascadeClassifier(cv2.data.haarcascades + "haarcascade_frontalface_default.xml")
    mouth_cascade = cv2.CascadeClassifier(cv2.data.haarcascades + "haarcascade_smile.xml")
    eye_glasses_cascade = cv2.CascadeClassifier(
        cv2.data.haarcascades + "haarcascade_eye_tree_eyeglasses.xml"
    )

    # Support single image testing as well as webcam/video streams
    image_exts = (".jpg", ".jpeg", ".png", ".bmp", ".webp")
    if args.source.lower().endswith(image_exts):
        img = cv2.imread(args.source)
        if img is None:
            print(f"[ERROR] Could not read image: {args.source}")
            return
        annotated, status, conf, sec = process_frame(
            img, model, face_cascade, mouth_cascade, eye_glasses_cascade
        )
        if "COMPLIANT (" not in status and status != "NO PERSON":
            log_violation(log_path, status, conf, "Yes" if sec else "No", args.source)
        cv2.imshow("Sterile-Zone PPE Compliance Monitor (Image Mode)", annotated)
        cv2.waitKey(0)
        cv2.destroyAllWindows()
        return

    source = int(args.source) if args.source.isdigit() else args.source
    cap = cv2.VideoCapture(source)
    if not cap.isOpened():
        print(f"[ERROR] Cannot open video source: {args.source}")
        return

    violation_frames = 0
    ALERT_THRESHOLD = 15  # ~0.5 sec anti-flicker buffer
    total_frames = 0
    compliant_frames = 0
    prev_time = time.time()

    print("[INFO] Running Sterile-Zone PPE Monitor. Press 'q' to quit.")

    while True:
        ret, frame = cap.read()
        if not ret:
            break

        annotated, status, conf, sec = process_frame(
            frame, model, face_cascade, mouth_cascade, eye_glasses_cascade
        )

        # Update telemetry & anti-flicker violation buffer
        if status != "NO PERSON":
            total_frames += 1
            if status.startswith("COMPLIANT"):
                compliant_frames += 1
                violation_frames = 0
            else:
                violation_frames += 1
                if violation_frames == ALERT_THRESHOLD:
                    log_violation(log_path, status, conf, "Yes" if sec else "No", str(source))

        # Calculate live FPS
        now = time.time()
        fps = 1.0 / max(now - prev_time, 1e-5)
        prev_time = now

        compliance_rate = (compliant_frames / total_frames * 100.0) if total_frames > 0 else 100.0

        # Top telemetry banner
        cv2.rectangle(annotated, (0, 0), (annotated.shape[1], 36), (30, 30, 30), -1)
        hud_text = f"STERILE ZONE MONITOR | FPS: {fps:.1f} | Compliance: {compliance_rate:.1f}%"
        cv2.putText(annotated, hud_text, (10, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)

        # Persistent violation warning banner
        if violation_frames >= ALERT_THRESHOLD:
            cv2.rectangle(
                annotated,
                (0, annotated.shape[0] - 42),
                (annotated.shape[1], annotated.shape[0]),
                (0, 0, 220),
                -1,
            )
            cv2.putText(
                annotated,
                f"VIOLATION LOGGED: {status}",
                (12, annotated.shape[0] - 14),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.7,
                (255, 255, 255),
                2,
            )

        cv2.imshow("Sterile-Zone PPE Compliance Monitor", annotated)
        if cv2.waitKey(1) & 0xFF == ord("q"):
            break

    cap.release()
    cv2.destroyAllWindows()
    print(f"[INFO] Session complete. Audit logs saved to {log_path}")


if __name__ == "__main__":
    main()
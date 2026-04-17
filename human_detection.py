"""
human_detection.py
------------------
Real-time human (person) detection using YOLOv8.

Usage:
    python human_detection.py [--source 0] [--model yolov8n.pt] [--conf 0.45]

Arguments:
    --source  Camera index or video file path (default: 0)
    --model   Path to YOLOv8 model weights (default: yolov8n.pt)
    --conf    Confidence threshold, 0-1 (default: 0.45)
"""

import cv2
import time
import argparse
import os
from ultralytics import YOLO

# ── CLI Arguments ──────────────────────────────────────────────────────────────
parser = argparse.ArgumentParser(description="Real-time Human Detection with YOLOv8")
parser.add_argument("--source", default="0", help="Camera index or video file path")
parser.add_argument("--model",  default="yolov8n.pt", help="Path to YOLOv8 weights")
parser.add_argument("--conf",   type=float, default=0.45, help="Confidence threshold (0-1)")
args = parser.parse_args()

# Parse source (handle int camera index vs file path)
source = int(args.source) if args.source.isdigit() else args.source

# ── Model Validation ───────────────────────────────────────────────────────────
if not os.path.exists(args.model):
    print(f"[ERROR] Model file not found: {args.model}")
    print("  Download with: yolo export model=yolov8n.pt format=pt")
    exit(1)

model = YOLO(args.model)

# ── Video Capture ──────────────────────────────────────────────────────────────
cap = cv2.VideoCapture(source)
if not cap.isOpened():
    print(f"[ERROR] Could not open source: {source}")
    exit(1)

# FPS tracking
fps_timer  = time.time()
fps_count  = 0
fps_display = 0.0

print(f"[INFO] Starting Human Detection | Source: {source} | Conf: {args.conf}")
print("[INFO] Press Q to quit")

while True:
    ret, frame = cap.read()
    if not ret:
        print("[INFO] Stream ended.")
        break

    # ── YOLO Inference ──────────────────────────────────────────────────────
    results = model(frame, verbose=False)

    person_count = 0

    for r in results:
        for box in r.boxes:
            cls  = int(box.cls[0])
            conf = float(box.conf[0])

            # Class 0 = person; apply confidence threshold
            if cls != 0 or conf < args.conf:
                continue

            person_count += 1
            x1, y1, x2, y2 = map(int, box.xyxy[0])
            label = f"Person {conf:.2f}"

            # Bounding box + label
            cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 220, 80), 2)
            # Label background
            (tw, th), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.55, 2)
            cv2.rectangle(frame, (x1, y1 - th - 8), (x1 + tw + 4, y1), (0, 220, 80), -1)
            cv2.putText(frame, label, (x1 + 2, y1 - 4),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 0, 0), 2)

    # ── FPS Counter ─────────────────────────────────────────────────────────
    fps_count += 1
    if time.time() - fps_timer >= 1.0:
        fps_display = fps_count / (time.time() - fps_timer)
        fps_count   = 0
        fps_timer   = time.time()

    # ── HUD Overlay ─────────────────────────────────────────────────────────
    hud_lines = [
        f"FPS: {fps_display:.1f}",
        f"Persons: {person_count}",
        f"Conf: {args.conf}",
    ]
    for i, line in enumerate(hud_lines):
        cv2.putText(frame, line, (10, 28 + i * 26),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.65, (0, 220, 80), 2)

    cv2.imshow("Human Detection [Q to quit]", frame)

    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()
print("[INFO] Human Detection stopped.")

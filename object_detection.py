"""
object_detection.py
--------------------
Real-time multi-class object detection using YOLOv8.
Highlights risky objects (knife, scissors, backpack) in red.

Usage:
    python object_detection.py [--source 0] [--model yolov8n.pt] [--conf 0.45]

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
parser = argparse.ArgumentParser(description="Real-time Object Detection with YOLOv8")
parser.add_argument("--source", default="0", help="Camera index or video file path")
parser.add_argument("--model",  default="yolov8n.pt", help="Path to YOLOv8 weights")
parser.add_argument("--conf",   type=float, default=0.45, help="Confidence threshold (0-1)")
args = parser.parse_args()

source = int(args.source) if args.source.isdigit() else args.source

# Risky object classes to highlight in red
RISKY_OBJECTS = {"knife", "scissors", "backpack"}

# ── Model Validation ───────────────────────────────────────────────────────────
if not os.path.exists(args.model):
    print(f"[ERROR] Model file not found: {args.model}")
    exit(1)

model = YOLO(args.model)

# ── Video Capture ──────────────────────────────────────────────────────────────
cap = cv2.VideoCapture(source)
if not cap.isOpened():
    print(f"[ERROR] Could not open source: {source}")
    exit(1)

# FPS tracking
fps_timer   = time.time()
fps_count   = 0
fps_display = 0.0

print(f"[INFO] Starting Object Detection | Source: {source} | Conf: {args.conf}")
print("[INFO] Press Q to quit")

while True:
    ret, frame = cap.read()
    if not ret:
        print("[INFO] Stream ended.")
        break

    # ── YOLO Inference ──────────────────────────────────────────────────────
    results = model(frame, verbose=False)

    risky_count = 0
    total_count = 0

    for r in results:
        for box in r.boxes:
            conf  = float(box.conf[0])
            if conf < args.conf:
                continue

            cls   = int(box.cls[0])
            label = model.names[cls]
            x1, y1, x2, y2 = map(int, box.xyxy[0])

            is_risky = label in RISKY_OBJECTS
            color    = (0, 0, 220) if is_risky else (0, 200, 255)
            total_count += 1
            if is_risky:
                risky_count += 1

            # ── Draw bounding box (single draw, color-coded) ────────────
            thickness = 3 if is_risky else 2
            cv2.rectangle(frame, (x1, y1), (x2, y2), color, thickness)

            # Label background pill
            display_label = f"{'⚠ ' if is_risky else ''}{label} {conf:.2f}"
            (tw, th), _ = cv2.getTextSize(display_label, cv2.FONT_HERSHEY_SIMPLEX, 0.55, 2)
            cv2.rectangle(frame, (x1, y1 - th - 8), (x1 + tw + 4, y1), color, -1)
            cv2.putText(frame, display_label, (x1 + 2, y1 - 4),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 0, 0), 2)

    # ── FPS Counter ─────────────────────────────────────────────────────────
    fps_count += 1
    if time.time() - fps_timer >= 1.0:
        fps_display = fps_count / (time.time() - fps_timer)
        fps_count   = 0
        fps_timer   = time.time()

    # ── HUD Overlay ─────────────────────────────────────────────────────────
    alert_color = (0, 0, 220) if risky_count > 0 else (0, 200, 255)
    hud_lines = [
        (f"FPS: {fps_display:.1f}",           (0, 200, 255)),
        (f"Objects: {total_count}",            (0, 200, 255)),
        (f"Risky: {risky_count}",              alert_color),
    ]
    for i, (line, col) in enumerate(hud_lines):
        cv2.putText(frame, line, (10, 28 + i * 26),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.65, col, 2)

    cv2.imshow("Object Detection [Q to quit]", frame)

    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()
print("[INFO] Object Detection stopped.")

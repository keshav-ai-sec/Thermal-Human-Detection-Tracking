"""
video_tracking.py
-----------------
GPU-accelerated human tracking in video files using YOLOv8 + ByteTrack.
Automatically falls back to CPU if no CUDA device is available.

Usage:
    python video_tracking.py [--video video.mp4] [--model yolov8n.pt] [--conf 0.4]

Arguments:
    --video  Path to input video file (default: video.mp4)
    --model  Path to YOLOv8 weights (default: yolov8n.pt)
    --conf   Confidence threshold, 0-1 (default: 0.40)
    --imgsz  Inference image size (default: 480)
"""

import cv2
import torch
import time
import argparse
import os
from ultralytics import YOLO

# ── CLI Arguments ──────────────────────────────────────────────────────────────
parser = argparse.ArgumentParser(description="GPU Human Tracking with YOLOv8")
parser.add_argument("--video", default="video.mp4", help="Path to video file")
parser.add_argument("--model", default="yolov8n.pt", help="Path to YOLOv8 weights")
parser.add_argument("--conf",  type=float, default=0.40, help="Confidence threshold")
parser.add_argument("--imgsz", type=int,   default=480,  help="Inference image size")
args = parser.parse_args()

# ── Device Setup (auto CUDA / CPU fallback) ────────────────────────────────────
device = "cuda" if torch.cuda.is_available() else "cpu"
use_half = (device == "cuda")          # FP16 only works on CUDA
print(f"[INFO] Using device: {device.upper()} | FP16: {use_half}")

# ── Model Validation ───────────────────────────────────────────────────────────
if not os.path.exists(args.model):
    print(f"[ERROR] Model file not found: {args.model}")
    exit(1)

model = YOLO(args.model)
model.to(device)

# ── Video Validation ───────────────────────────────────────────────────────────
if not os.path.exists(args.video):
    print(f"[ERROR] Video file not found: {args.video}")
    exit(1)

cap = cv2.VideoCapture(args.video)
if not cap.isOpened():
    print(f"[ERROR] Could not open video: {args.video}")
    exit(1)

video_fps   = cap.get(cv2.CAP_PROP_FPS)
total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
print(f"[INFO] Video: {args.video} | FPS: {video_fps:.1f} | Frames: {total_frames}")
print("[INFO] Press Q to quit")

# FPS tracking
fps_timer   = time.time()
fps_count   = 0
fps_display = 0.0
frame_num   = 0

while True:
    ret, frame = cap.read()
    if not ret:
        print("[INFO] Video ended.")
        break

    frame_num += 1

    # ── YOLOv8 Tracking ─────────────────────────────────────────────────────
    results = model.track(
        frame,
        persist=True,          # maintain tracker state across frames
        classes=[0],           # person only
        device=device,         # use auto-detected device (not hardcoded 0)
        imgsz=args.imgsz,
        conf=args.conf,
        half=use_half,         # FP16 only on CUDA
        verbose=False,
    )

    person_count = 0

    for r in results:
        if r.boxes is None:
            continue

        boxes = r.boxes.xyxy
        ids   = r.boxes.id
        confs = r.boxes.conf

        for i in range(len(boxes)):
            x1, y1, x2, y2 = map(int, boxes[i])
            track_id = int(ids[i]) if ids is not None else 0
            conf_val = float(confs[i]) if confs is not None else 0.0
            person_count += 1

            # Color cycles through a palette by track ID
            hue = (track_id * 37) % 180
            color_hsv = cv2.cvtColor(
                __import__('numpy').uint8([[[hue, 220, 220]]]), cv2.COLOR_HSV2BGR
            )[0][0].tolist()

            cv2.rectangle(frame, (x1, y1), (x2, y2), color_hsv, 2)

            id_label = f"ID {track_id}  {conf_val:.2f}"
            (tw, th), _ = cv2.getTextSize(id_label, cv2.FONT_HERSHEY_SIMPLEX, 0.55, 2)
            cv2.rectangle(frame, (x1, y1 - th - 8), (x1 + tw + 4, y1), color_hsv, -1)
            cv2.putText(frame, id_label, (x1 + 2, y1 - 4),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 0, 0), 2)

    # ── FPS Counter ─────────────────────────────────────────────────────────
    fps_count += 1
    if time.time() - fps_timer >= 1.0:
        fps_display = fps_count / (time.time() - fps_timer)
        fps_count   = 0
        fps_timer   = time.time()

    # ── HUD Overlay ─────────────────────────────────────────────────────────
    progress = f"{frame_num}/{total_frames}" if total_frames > 0 else str(frame_num)
    hud_lines = [
        f"FPS: {fps_display:.1f}",
        f"Persons: {person_count}",
        f"Frame: {progress}",
        f"Device: {device.upper()}",
    ]
    for i, line in enumerate(hud_lines):
        cv2.putText(frame, line, (10, 28 + i * 26),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.65, (0, 220, 80), 2)

    cv2.imshow("GPU Human Tracking [Q to quit]", frame)

    # waitKey controls pacing (no blocking sleep that disrupts event loop)
    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()
print(f"[INFO] Tracking stopped at frame {frame_num}.")
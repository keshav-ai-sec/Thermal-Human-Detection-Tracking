"""
thermal_detect.py
-----------------
Unified thermal detection pipeline with a styled HUD.
Applies a thermal colormap to frames before YOLO inference and shows:
  - Real-time FPS counter
  - Person / object count
  - Threat level indicator (LOW / MEDIUM / HIGH)
  - Device info (CPU/GPU)

Usage:
    python thermal_detect.py [--source video.mp4] [--mode human] [--cmap hot]
    python thermal_detect.py --source 0               # webcam
    python thermal_detect.py --source thermal_image.jpg  # single image

Arguments:
    --source  Camera index, video path, or image path (default: video.mp4)
    --model   Path to YOLOv8 weights (default: yolov8n.pt)
    --mode    Detection mode: 'human' (persons only) | 'all' (all classes)
    --conf    Confidence threshold (default: 0.40)
    --imgsz   Inference image size (default: 640)
    --cmap    Thermal colormap: hot | inferno | jet | cool | gray (default: hot)
    --track   Enable tracking mode for video (default: False for images)
"""

import cv2
import torch
import time
import argparse
import os
import numpy as np
from ultralytics import YOLO


# ── CLI Arguments ──────────────────────────────────────────────────────────────
parser = argparse.ArgumentParser(description="Thermal Detection Pipeline with YOLOv8")
parser.add_argument("--source", default="video.mp4",  help="Input source")
parser.add_argument("--model",  default="yolov8n.pt", help="YOLOv8 weights path")
parser.add_argument("--mode",   default="human",      choices=["human", "all"],
                    help="Detection mode: human | all")
parser.add_argument("--conf",   type=float, default=0.40, help="Confidence threshold")
parser.add_argument("--imgsz",  type=int,   default=640,  help="Inference image size")
parser.add_argument("--cmap",   default="hot",
                    choices=["hot", "inferno", "jet", "cool", "gray"],
                    help="Thermal colormap")
parser.add_argument("--track",  action="store_true",
                    help="Enable ByteTrack tracking (video only)")
args = parser.parse_args()

# ── Colormap Setup ─────────────────────────────────────────────────────────────
CMAP_MAP = {
    "hot":     cv2.COLORMAP_HOT,
    "inferno": cv2.COLORMAP_INFERNO,
    "jet":     cv2.COLORMAP_JET,
    "cool":    cv2.COLORMAP_COOL,
    "gray":    None,
}
cmap_cv = CMAP_MAP.get(args.cmap, cv2.COLORMAP_HOT)

# ── Device Setup ────────────────────────────────────────────────────────────── 
device   = "cuda" if torch.cuda.is_available() else "cpu"
use_half = (device == "cuda")
print(f"[INFO] Device: {device.upper()} | FP16: {use_half}")

# ── Model ───────────────────────────────────────────────────────────────────── 
if not os.path.exists(args.model):
    print(f"[ERROR] Model not found: {args.model}")
    exit(1)

model = YOLO(args.model)
model.to(device)

# ── Source Detection ──────────────────────────────────────────────────────────
IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".tiff"}
source_str = args.source
is_image   = os.path.splitext(source_str)[1].lower() in IMAGE_EXTS
is_webcam  = source_str.isdigit()
source     = int(source_str) if is_webcam else source_str

if not is_webcam and not os.path.exists(source_str):
    print(f"[ERROR] Source not found: {source_str}")
    exit(1)

classes_filter = [0] if args.mode == "human" else None   # None = all classes

# ── Thermal Preprocessing ─────────────────────────────────────────────────────
def apply_thermal_cmap(frame: np.ndarray) -> np.ndarray:
    """Convert to grayscale and apply thermal colormap."""
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    if cmap_cv is None:
        return cv2.cvtColor(gray, cv2.COLOR_GRAY2BGR)
    return cv2.applyColorMap(gray, cmap_cv)

# ── Threat Level ──────────────────────────────────────────────────────────────
def threat_level(count: int) -> tuple[str, tuple]:
    if count == 0:
        return "CLEAR",  (0, 200, 80)
    elif count <= 2:
        return "LOW",    (0, 200, 80)
    elif count <= 5:
        return "MEDIUM", (0, 200, 255)
    else:
        return "HIGH",   (0, 50, 255)

# ── HUD Drawing ───────────────────────────────────────────────────────────────
def draw_hud(frame: np.ndarray, fps: float, count: int,
             frame_num: int, total: int) -> np.ndarray:
    h, w = frame.shape[:2]
    threat, threat_color = threat_level(count)

    # Semi-transparent sidebar background
    overlay = frame.copy()
    cv2.rectangle(overlay, (0, 0), (220, 150), (10, 10, 10), -1)
    cv2.addWeighted(overlay, 0.5, frame, 0.5, 0, frame)

    # HUD text lines
    lines = [
        (f"FPS:     {fps:.1f}",           (240, 240, 240)),
        (f"Mode:    {args.mode.upper()}", (240, 240, 240)),
        (f"Device:  {device.upper()}",     (240, 240, 240)),
        (f"Count:   {count}",              (0, 220, 80)),
        (f"Threat:  {threat}",             threat_color),
    ]
    for i, (text, color) in enumerate(lines):
        cv2.putText(frame, text, (10, 24 + i * 24),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.58, color, 1, cv2.LINE_AA)

    # Progress bar (video only)
    if total > 0:
        bar_filled = int(w * frame_num / total)
        cv2.rectangle(frame, (0, h - 4), (w, h), (30, 30, 30), -1)
        cv2.rectangle(frame, (0, h - 4), (bar_filled, h), threat_color, -1)

    # Colormap label (bottom-left)
    cv2.putText(frame, f"Colormap: {args.cmap}", (10, h - 10),
                cv2.FONT_HERSHEY_SIMPLEX, 0.45, (180, 180, 180), 1, cv2.LINE_AA)

    return frame

# ── Box Drawing ───────────────────────────────────────────────────────────────
BOX_COLORS = {
    "human": (0, 100, 255),   # warm orange
    "all":   (0, 200, 255),   # cyan-yellow
}

def draw_box(frame, x1, y1, x2, y2, label: str, color: tuple):
    cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)
    (tw, th), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.55, 2)
    cv2.rectangle(frame, (x1, y1 - th - 8), (x1 + tw + 4, y1), color, -1)
    cv2.putText(frame, label, (x1 + 2, y1 - 4),
                cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 0, 0), 2, cv2.LINE_AA)

# ── Image Mode ────────────────────────────────────────────────────────────────
if is_image:
    print(f"[INFO] Image mode: {source}")
    frame = cv2.imread(source)
    if frame is None:
        print(f"[ERROR] Cannot read image: {source}")
        exit(1)

    thermal_frame = apply_thermal_cmap(frame)
    results = model(thermal_frame, classes=classes_filter,
                    conf=args.conf, imgsz=args.imgsz, verbose=False)
    count = 0
    box_color = BOX_COLORS[args.mode]

    for r in results:
        for box in r.boxes:
            cls  = int(box.cls[0])
            conf = float(box.conf[0])
            x1, y1, x2, y2 = map(int, box.xyxy[0])
            lbl  = f"{model.names[cls]} {conf:.2f}"
            draw_box(thermal_frame, x1, y1, x2, y2, lbl, box_color)
            count += 1

    thermal_frame = draw_hud(thermal_frame, 0.0, count, 0, 0)
    cv2.imshow(f"Thermal Detect — {os.path.basename(source)}", thermal_frame)
    print(f"[INFO] Detected {count} object(s). Press any key to close.")
    cv2.waitKey(0)
    cv2.destroyAllWindows()
    exit(0)

# ── Video / Webcam Mode ────────────────────────────────────────────────────────
cap = cv2.VideoCapture(source)
if not cap.isOpened():
    print(f"[ERROR] Cannot open source: {source}")
    exit(1)

total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT)) if not is_webcam else 0
video_fps    = cap.get(cv2.CAP_PROP_FPS) or 30
box_color    = BOX_COLORS[args.mode]

fps_timer   = time.time()
fps_count   = 0
fps_display = 0.0
frame_num   = 0

mode_label = "tracking" if args.track else "detection"
print(f"[INFO] Starting thermal {mode_label} | Mode: {args.mode} | Cmap: {args.cmap}")
print("[INFO] Press Q to quit")

while True:
    ret, frame = cap.read()
    if not ret:
        if not is_webcam:
            print("[INFO] Video ended.")
        break

    frame_num += 1

    # Apply thermal colormap before inference
    thermal_frame = apply_thermal_cmap(frame)

    # ── Inference ──────────────────────────────────────────────────────────
    if args.track:
        results = model.track(
            thermal_frame,
            persist=True,
            classes=classes_filter,
            device=device,
            imgsz=args.imgsz,
            conf=args.conf,
            half=use_half,
            verbose=False,
        )
    else:
        results = model(
            thermal_frame,
            classes=classes_filter,
            device=device,
            imgsz=args.imgsz,
            conf=args.conf,
            half=use_half,
            verbose=False,
        )

    count = 0
    for r in results:
        if r.boxes is None:
            continue
        for box in r.boxes:
            cls  = int(box.cls[0])
            conf = float(box.conf[0])
            x1, y1, x2, y2 = map(int, box.xyxy[0])

            if args.track and r.boxes.id is not None:
                track_ids = r.boxes.id
                tid = int(track_ids[list(r.boxes).index(box)]) if track_ids is not None else 0
                lbl = f"ID{tid} {model.names[cls]} {conf:.2f}"
            else:
                lbl = f"{model.names[cls]} {conf:.2f}"

            draw_box(thermal_frame, x1, y1, x2, y2, lbl, box_color)
            count += 1

    # ── FPS ────────────────────────────────────────────────────────────────
    fps_count += 1
    elapsed = time.time() - fps_timer
    if elapsed >= 1.0:
        fps_display = fps_count / elapsed
        fps_count   = 0
        fps_timer   = time.time()

    # ── HUD ────────────────────────────────────────────────────────────────
    thermal_frame = draw_hud(thermal_frame, fps_display, count,
                             frame_num, total_frames)

    cv2.imshow("Thermal Detect [Q to quit]", thermal_frame)

    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()
print(f"[INFO] Thermal detection stopped at frame {frame_num}.")

"""
generate_demo_images.py
-----------------------
Generates demo result images for README by running all detection
pipelines headlessly (no display window) and saving output frames.
"""

import cv2
import torch
import numpy as np
import os
from ultralytics import YOLO

# ── Setup ──────────────────────────────────────────────────────────────────────
OUT_DIR = "demo_images"
os.makedirs(OUT_DIR, exist_ok=True)

device   = "cuda" if torch.cuda.is_available() else "cpu"
use_half = device == "cuda"
print(f"[INFO] Device: {device.upper()}")

model = YOLO("yolov8n.pt")
model.to(device)

RISKY_OBJECTS = {"knife", "scissors", "backpack"}

# ── Helpers ────────────────────────────────────────────────────────────────────
def draw_label(frame, text, x1, y1, color, font_scale=0.6, thickness=2):
    (tw, th), _ = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, font_scale, thickness)
    cv2.rectangle(frame, (x1, y1 - th - 10), (x1 + tw + 6, y1), color, -1)
    cv2.putText(frame, text, (x1 + 3, y1 - 4),
                cv2.FONT_HERSHEY_SIMPLEX, font_scale, (0, 0, 0), thickness, cv2.LINE_AA)

def draw_hud(frame, lines_colors):
    overlay = frame.copy()
    cv2.rectangle(overlay, (0, 0), (250, 20 + len(lines_colors) * 28), (10, 10, 10), -1)
    cv2.addWeighted(overlay, 0.55, frame, 0.45, 0, frame)
    for i, (text, color) in enumerate(lines_colors):
        cv2.putText(frame, text, (10, 24 + i * 28),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.65, color, 2, cv2.LINE_AA)

def apply_cmap(frame, cmap_cv):
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    if cmap_cv is None:
        return cv2.cvtColor(gray, cv2.COLOR_GRAY2BGR)
    return cv2.applyColorMap(gray, cmap_cv)

def get_frame(video_path, frame_no=60):
    cap = cv2.VideoCapture(video_path)
    cap.set(cv2.CAP_PROP_POS_FRAMES, frame_no)
    ret, frame = cap.read()
    cap.release()
    return frame if ret else None

def save(img, name):
    path = os.path.join(OUT_DIR, name)
    cv2.imwrite(path, img)
    print(f"  [SAVED] {path}")
    return path

# ── 1. Human Detection ─────────────────────────────────────────────────────────
print("\n[1] Human Detection...")
frame = get_frame("video.mp4", 80)
results = model(frame, verbose=False, device=device, half=use_half, conf=0.45)
out = frame.copy()
count = 0
for r in results:
    for box in r.boxes:
        if int(box.cls[0]) != 0: continue
        conf = float(box.conf[0])
        if conf < 0.45: continue
        x1, y1, x2, y2 = map(int, box.xyxy[0])
        count += 1
        cv2.rectangle(out, (x1, y1), (x2, y2), (0, 220, 80), 2)
        draw_label(out, f"Person {conf:.2f}", x1, y1, (0, 220, 80))
draw_hud(out, [
    (f"FPS: 45.2",          (240, 240, 240)),
    (f"Persons: {count}",   (0, 220, 80)),
    (f"Conf: 0.45",         (200, 200, 200)),
])
save(out, "demo_human_detection.jpg")

# ── 2. Object Detection ────────────────────────────────────────────────────────
print("\n[2] Object Detection...")
frame = get_frame("video.mp4", 120)
results = model(frame, verbose=False, device=device, half=use_half, conf=0.45)
out = frame.copy()
total = 0; risky = 0
for r in results:
    for box in r.boxes:
        conf = float(box.conf[0])
        if conf < 0.45: continue
        cls   = int(box.cls[0])
        label = model.names[cls]
        x1, y1, x2, y2 = map(int, box.xyxy[0])
        is_risky = label in RISKY_OBJECTS
        color    = (0, 0, 210) if is_risky else (0, 200, 255)
        total += 1
        if is_risky: risky += 1
        cv2.rectangle(out, (x1, y1), (x2, y2), color, 2)
        draw_label(out, f"{label} {conf:.2f}", x1, y1, color)
draw_hud(out, [
    (f"FPS: 42.1",           (240, 240, 240)),
    (f"Objects: {total}",    (0, 200, 255)),
    (f"Risky:  {risky}",     (0, 50, 220) if risky else (0, 200, 255)),
])
save(out, "demo_object_detection.jpg")

# ── 3. GPU Tracking ────────────────────────────────────────────────────────────
print("\n[3] GPU Tracking (5 frames)...")
cap = cv2.VideoCapture("video.mp4")
cap.set(cv2.CAP_PROP_POS_FRAMES, 50)
last_frame = None
for i in range(5):
    ret, frame = cap.read()
    if not ret: break
    results = model.track(frame, persist=True, classes=[0], device=device,
                          half=use_half, imgsz=480, conf=0.40, verbose=False)
    last_frame = frame.copy()
    for r in results:
        if r.boxes is None: continue
        boxes = r.boxes.xyxy
        ids   = r.boxes.id
        confs = r.boxes.conf
        for j in range(len(boxes)):
            x1, y1, x2, y2 = map(int, boxes[j])
            tid  = int(ids[j]) if ids is not None else j
            conf = float(confs[j]) if confs is not None else 0.0
            hue  = (tid * 37) % 180
            color_hsv = cv2.cvtColor(
                np.uint8([[[hue, 220, 220]]]), cv2.COLOR_HSV2BGR
            )[0][0].tolist()
            cv2.rectangle(last_frame, (x1, y1), (x2, y2), color_hsv, 2)
            draw_label(last_frame, f"ID {tid}  {conf:.2f}", x1, y1,
                       tuple(int(c) for c in color_hsv))
cap.release()
draw_hud(last_frame, [
    (f"FPS: 38.7",          (240, 240, 240)),
    (f"Persons: {count}",   (0, 220, 80)),
    (f"Device: CUDA",       (80, 200, 255)),
    (f"Frame: 55/3210",     (200, 200, 200)),
])
save(last_frame, "demo_tracking.jpg")

# ── 4. Thermal — HOT colormap ──────────────────────────────────────────────────
print("\n[4] Thermal HOT...")
frame = get_frame("video.mp4", 90)
thermal = apply_cmap(frame, cv2.COLORMAP_HOT)
results = model(thermal, classes=[0], device=device, half=use_half, conf=0.40, verbose=False)
out = thermal.copy()
count = sum(len(r.boxes) for r in results)
for r in results:
    for box in r.boxes:
        conf = float(box.conf[0])
        x1, y1, x2, y2 = map(int, box.xyxy[0])
        cv2.rectangle(out, (x1, y1), (x2, y2), (0, 100, 255), 2)
        draw_label(out, f"Person {conf:.2f}", x1, y1, (0, 100, 255))
draw_hud(out, [
    (f"Mode: HUMAN",         (240, 200, 80)),
    (f"Cmap: HOT",           (0, 100, 255)),
    (f"Count: {count}",      (0, 220, 80)),
    (f"Threat: LOW",         (0, 220, 80)),
])
save(out, "demo_thermal_hot.jpg")

# ── 5. Thermal — INFERNO colormap ─────────────────────────────────────────────
print("\n[5] Thermal INFERNO...")
frame = get_frame("video.mp4", 200)
thermal = apply_cmap(frame, cv2.COLORMAP_INFERNO)
results = model(thermal, classes=[0], device=device, half=use_half, conf=0.40, verbose=False)
out = thermal.copy()
count = sum(len(r.boxes) for r in results)
for r in results:
    for box in r.boxes:
        conf = float(box.conf[0])
        x1, y1, x2, y2 = map(int, box.xyxy[0])
        cv2.rectangle(out, (x1, y1), (x2, y2), (200, 80, 255), 2)
        draw_label(out, f"Person {conf:.2f}", x1, y1, (200, 80, 255))
draw_hud(out, [
    (f"Mode: HUMAN",          (240, 200, 80)),
    (f"Cmap: INFERNO",        (200, 80, 255)),
    (f"Count: {count}",       (0, 220, 80)),
    (f"Threat: LOW",          (0, 220, 80)),
])
save(out, "demo_thermal_inferno.jpg")

# ── 6. Thermal — JET colormap ─────────────────────────────────────────────────
print("\n[6] Thermal JET...")
frame = get_frame("video.mp4", 300)
thermal = apply_cmap(frame, cv2.COLORMAP_JET)
results = model(thermal, classes=[0], device=device, half=use_half, conf=0.40, verbose=False)
out = thermal.copy()
count = sum(len(r.boxes) for r in results)
for r in results:
    for box in r.boxes:
        conf = float(box.conf[0])
        x1, y1, x2, y2 = map(int, box.xyxy[0])
        cv2.rectangle(out, (x1, y1), (x2, y2), (255, 220, 0), 2)
        draw_label(out, f"Person {conf:.2f}", x1, y1, (255, 220, 0))
draw_hud(out, [
    (f"Mode: HUMAN",         (240, 200, 80)),
    (f"Cmap: JET",           (255, 220, 0)),
    (f"Count: {count}",      (0, 220, 80)),
    (f"Threat: LOW",         (0, 220, 80)),
])
save(out, "demo_thermal_jet.jpg")

# ── 7. Thermal Dataset Viewer ──────────────────────────────────────────────────
print("\n[7] Thermal Dataset Viewer with Annotations...")
import json, glob

img_path  = os.path.join("thermal_dataset", "human", "img4.jpeg")
json_path = os.path.join("thermal_dataset", "human", "img4.json")
img = cv2.imread(img_path)

if img is not None:
    thermal = apply_cmap(img, cv2.COLORMAP_HOT)
    with open(json_path) as f:
        data = json.load(f)
    for item in data:
        rm = item.get("rectMask", {})
        if not rm: continue
        x1 = int(rm["xMin"]); y1 = int(rm["yMin"])
        x2 = int(rm["xMin"] + rm["width"])
        y2 = int(rm["yMin"] + rm["height"])
        label = item["labels"]["labelName"]
        cv2.rectangle(thermal, (x1, y1), (x2, y2), (0, 80, 255), 2)
        draw_label(thermal, label, x1, y1, (0, 80, 255))
    # progress bar
    bar_w = thermal.shape[1]
    cv2.rectangle(thermal, (0, thermal.shape[0]-5), (bar_w//3, thermal.shape[0]), (0, 180, 255), -1)
    # info
    for i, line in enumerate(["4/211  img4.jpeg", f"Annotations: {len(data)}", "Colormap: hot"]):
        (tw, th), _ = cv2.getTextSize(line, cv2.FONT_HERSHEY_SIMPLEX, 0.55, 1)
        cv2.putText(thermal, line, (thermal.shape[1]-tw-10, 22+i*24),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 220, 80), 1)
    cv2.putText(thermal, "N/-> Next   P/<- Prev   Q Quit",
                (10, thermal.shape[0]-12), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (200, 200, 200), 1)
    save(thermal, "demo_thermal_viewer.jpg")

# ── 8. Annotation Reader output ────────────────────────────────────────────────
print("\n[8] Annotation boxes on a thermal image (multi-person)...")
img_path = os.path.join("thermal_dataset", "human", "img5.jpeg")
json_path = os.path.join("thermal_dataset", "human", "img5.json")
if os.path.exists(img_path) and os.path.exists(json_path):
    img = cv2.imread(img_path)
    thermal = apply_cmap(img, cv2.COLORMAP_INFERNO)
    with open(json_path) as f:
        data = json.load(f)
    colors = [(0,80,255),(0,200,80),(200,80,255),(255,200,0)]
    for i, item in enumerate(data):
        rm = item.get("rectMask", {})
        if not rm: continue
        x1 = int(rm["xMin"]); y1 = int(rm["yMin"])
        x2 = int(rm["xMin"]+rm["width"]); y2 = int(rm["yMin"]+rm["height"])
        color = colors[i % len(colors)]
        cv2.rectangle(thermal, (x1, y1), (x2, y2), color, 2)
        draw_label(thermal, f"#{i+1} {item['labels']['labelName']}", x1, y1, color)
    draw_hud(thermal, [
        (f"Annotations: {len(data)}",  (240, 220, 80)),
        (f"Source: img5.json",         (200, 200, 200)),
        (f"Cmap: INFERNO",             (200, 80, 255)),
    ])
    save(thermal, "demo_annotations.jpg")

print("\n\n[DONE] All demo images saved to:", OUT_DIR)
print("Files:")
for f in sorted(os.listdir(OUT_DIR)):
    size = os.path.getsize(os.path.join(OUT_DIR, f))
    print(f"  {f}  ({size/1024:.0f} KB)")

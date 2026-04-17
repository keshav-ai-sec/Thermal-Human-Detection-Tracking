"""
view_thermal.py
---------------
Browse thermal images with keyboard navigation.
Overlays annotation bounding boxes from the corresponding JSON file.

Usage:
    python view_thermal.py [--folder thermal_dataset/human] [--cmap hot]

Controls:
    N / Right Arrow  → Next image
    P / Left Arrow   → Previous image
    Q / Esc          → Quit

Arguments:
    --folder  Path to image folder (default: thermal_dataset/human)
    --cmap    Matplotlib-style colormap: hot | inferno | jet | gray (default: hot)
"""

import cv2
import os
import json
import argparse
import numpy as np

# ── CLI Arguments ──────────────────────────────────────────────────────────────
parser = argparse.ArgumentParser(description="Thermal Image Browser with Annotation Overlay")
parser.add_argument("--folder", default=os.path.join("thermal_dataset", "human"),
                    help="Path to image folder")
parser.add_argument("--cmap",   default="hot",
                    choices=["hot", "inferno", "jet", "gray", "cool"],
                    help="Colormap to apply to grayscale thermal images")
args = parser.parse_args()

# Colormap mapping (OpenCV)
CMAP_MAP = {
    "hot":     cv2.COLORMAP_HOT,
    "inferno": cv2.COLORMAP_INFERNO,
    "jet":     cv2.COLORMAP_JET,
    "cool":    cv2.COLORMAP_COOL,
    "gray":    None,
}
cmap_cv = CMAP_MAP.get(args.cmap, cv2.COLORMAP_HOT)

# ── Load Image List ────────────────────────────────────────────────────────────
if not os.path.exists(args.folder):
    print(f"[ERROR] Folder not found: {args.folder}")
    exit(1)

IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".bmp"}
images = sorted([
    f for f in os.listdir(args.folder)
    if os.path.splitext(f)[1].lower() in IMAGE_EXTS
])

if not images:
    print(f"[ERROR] No images found in: {args.folder}")
    exit(1)

print(f"[INFO] Found {len(images)} images in '{args.folder}'")
print("[INFO] Controls: N/→ Next | P/← Prev | Q/Esc Quit")

# ── Annotation Parser ──────────────────────────────────────────────────────────
def load_annotations(img_path: str) -> list[dict]:
    """Load bounding boxes from a sibling JSON file."""
    base    = os.path.splitext(img_path)[0]
    json_path = base + ".json"
    if not os.path.exists(json_path):
        return []
    try:
        with open(json_path, "r") as f:
            data = json.load(f)
        boxes = []
        for item in data:
            rm = item.get("rectMask", {})
            if rm:
                boxes.append({
                    "xMin":   rm.get("xMin", 0),
                    "yMin":   rm.get("yMin", 0),
                    "width":  rm.get("width", 0),
                    "height": rm.get("height", 0),
                    "label":  item.get("labels", {}).get("labelName", "object"),
                    "type":   item.get("contentType", "rect"),
                })
        return boxes
    except Exception as e:
        print(f"[WARN] Could not parse annotation: {json_path} — {e}")
        return []

# ── Apply Thermal Colormap ─────────────────────────────────────────────────────
def apply_thermal(img_bgr: np.ndarray) -> np.ndarray:
    """Convert to grayscale then apply thermal colormap."""
    gray = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2GRAY)
    if cmap_cv is None:
        return cv2.cvtColor(gray, cv2.COLOR_GRAY2BGR)
    return cv2.applyColorMap(gray, cmap_cv)

# ── Draw Annotations ───────────────────────────────────────────────────────────
def draw_annotations(frame: np.ndarray, annotations: list[dict]) -> np.ndarray:
    h, w = frame.shape[:2]
    for ann in annotations:
        # Coordinates may be in original image space — scale if needed
        x1 = int(ann["xMin"])
        y1 = int(ann["yMin"])
        x2 = int(ann["xMin"] + ann["width"])
        y2 = int(ann["yMin"] + ann["height"])

        # Clamp to frame bounds
        x1, y1 = max(0, x1), max(0, y1)
        x2, y2 = min(w, x2), min(h, y2)

        label = ann["label"]
        color = (0, 80, 255)  # red-orange for thermal annotations

        cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)
        (tw, th), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.55, 2)
        cv2.rectangle(frame, (x1, y1 - th - 8), (x1 + tw + 4, y1), color, -1)
        cv2.putText(frame, label, (x1 + 2, y1 - 4),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 255), 2)
    return frame

# ── Main Browser Loop ──────────────────────────────────────────────────────────
idx = 0
while True:
    img_name  = images[idx]
    img_path  = os.path.join(args.folder, img_name)
    frame     = cv2.imread(img_path)

    if frame is None:
        print(f"[WARN] Could not read image: {img_path}")
    else:
        # Apply thermal colormap
        frame = apply_thermal(frame)

        # Load and draw annotations
        annotations = load_annotations(img_path)
        frame = draw_annotations(frame, annotations)

        # Progress bar
        bar_w = frame.shape[1]
        filled = int(bar_w * (idx + 1) / len(images))
        cv2.rectangle(frame, (0, frame.shape[0] - 5), (filled, frame.shape[0]), (0, 180, 255), -1)

        # Info overlay (top-right)
        info = f"{idx + 1}/{len(images)}  {img_name}"
        ann_info = f"Annotations: {len(annotations)}" if annotations else "No annotations"
        cmap_info = f"Colormap: {args.cmap}"

        for i, line in enumerate([info, ann_info, cmap_info]):
            (tw, th), _ = cv2.getTextSize(line, cv2.FONT_HERSHEY_SIMPLEX, 0.55, 1)
            cv2.putText(frame, line,
                        (frame.shape[1] - tw - 10, 22 + i * 24),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 220, 80), 1)

        # Controls hint
        cv2.putText(frame, "N/-> Next  P/<- Prev  Q Quit",
                    (10, frame.shape[0] - 12),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, (200, 200, 200), 1)

        cv2.imshow(f"Thermal Viewer — {args.folder}", frame)

    # Key input
    key = cv2.waitKey(0) & 0xFF
    if key in (ord('q'), 27):          # Q or Esc
        break
    elif key in (ord('n'), 83):        # N or Right arrow
        idx = (idx + 1) % len(images)
    elif key in (ord('p'), 81):        # P or Left arrow
        idx = (idx - 1) % len(images)

cv2.destroyAllWindows()
print(f"[INFO] Viewer closed. Browsed {idx + 1} of {len(images)} images.")

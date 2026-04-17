"""
annotation_reader.py
---------------------
Utility module to parse the custom JSON annotation format used in this
thermal dataset. Each JSON file contains a list of annotation objects
with polygon or rect bounding boxes.

Usage (standalone test):
    python annotation_reader.py

Usage (as a module):
    from annotation_reader import load_annotations, annotations_to_yolo
"""

import json
import os
import glob
from dataclasses import dataclass, field


@dataclass
class BoundingBox:
    """Normalized or pixel-space bounding box from a thermal annotation."""
    label: str
    content_type: str          # 'rect' or 'polygon'
    x_min: float
    y_min: float
    width: float
    height: float
    polygon_points: list = field(default_factory=list)

    @property
    def x_max(self) -> float:
        return self.x_min + self.width

    @property
    def y_max(self) -> float:
        return self.y_min + self.height

    @property
    def center_x(self) -> float:
        return self.x_min + self.width / 2

    @property
    def center_y(self) -> float:
        return self.y_min + self.height / 2

    def to_xyxy(self) -> tuple[int, int, int, int]:
        """Return integer pixel coords (x1, y1, x2, y2)."""
        return (int(self.x_min), int(self.y_min),
                int(self.x_max), int(self.y_max))

    def to_yolo(self, img_w: int, img_h: int) -> tuple[float, float, float, float]:
        """
        Return YOLO-format (cx, cy, w, h) normalized by image dimensions.
        Useful for converting annotations to a training-ready format.
        """
        cx = self.center_x / img_w
        cy = self.center_y / img_h
        w  = self.width    / img_w
        h  = self.height   / img_h
        return (cx, cy, w, h)


def load_annotations(json_path: str) -> list[BoundingBox]:
    """
    Parse a thermal annotation JSON file and return a list of BoundingBox objects.

    Args:
        json_path: Absolute or relative path to the .json annotation file.

    Returns:
        List of BoundingBox objects. Empty list if file missing / parse error.
    """
    if not os.path.exists(json_path):
        return []

    try:
        with open(json_path, "r", encoding="utf-8") as f:
            data = json.load(f)
    except (json.JSONDecodeError, OSError) as e:
        print(f"[WARN] Could not parse {json_path}: {e}")
        return []

    boxes = []
    for item in data:
        rect_mask = item.get("rectMask", {})
        label_info = item.get("labels", {})

        if not rect_mask:
            continue  # skip items with no bounding box

        label        = label_info.get("labelName", "unknown")
        content_type = item.get("contentType", "rect")

        # Extract polygon points if present
        polygon_pts = []
        if content_type == "polygon":
            polygon_pts = [
                (pt.get("x", 0), pt.get("y", 0))
                for pt in item.get("content", [])
            ]

        box = BoundingBox(
            label=label,
            content_type=content_type,
            x_min=rect_mask.get("xMin", 0.0),
            y_min=rect_mask.get("yMin", 0.0),
            width=rect_mask.get("width", 0.0),
            height=rect_mask.get("height", 0.0),
            polygon_points=polygon_pts,
        )
        boxes.append(box)

    return boxes


def load_annotations_for_image(img_path: str) -> list[BoundingBox]:
    """
    Convenience wrapper: given an image path, loads its sibling .json file.

    Args:
        img_path: Path to the image file (.jpg, .jpeg, .png, etc.)

    Returns:
        List of BoundingBox objects.
    """
    base = os.path.splitext(img_path)[0]
    return load_annotations(base + ".json")


def scan_dataset(folder: str) -> dict[str, list[BoundingBox]]:
    """
    Scan an entire folder and return a mapping of image_path → annotations.

    Args:
        folder: Directory containing images and JSON annotation files.

    Returns:
        Dict mapping image path to list of BoundingBox objects.
    """
    IMAGE_EXTS = ("*.jpg", "*.jpeg", "*.png", "*.bmp")
    results = {}

    for ext in IMAGE_EXTS:
        for img_path in glob.glob(os.path.join(folder, ext)):
            boxes = load_annotations_for_image(img_path)
            results[img_path] = boxes

    return results


# ── Standalone test ────────────────────────────────────────────────────────────
if __name__ == "__main__":
    TEST_FOLDER = os.path.join("thermal_dataset", "human")

    if not os.path.exists(TEST_FOLDER):
        print(f"[ERROR] Test folder not found: {TEST_FOLDER}")
        exit(1)

    print(f"[INFO] Scanning: {TEST_FOLDER}\n")
    dataset = scan_dataset(TEST_FOLDER)

    total_images     = len(dataset)
    annotated        = sum(1 for v in dataset.values() if v)
    total_boxes      = sum(len(v) for v in dataset.values())
    poly_count       = sum(
        sum(1 for b in v if b.content_type == "polygon")
        for v in dataset.values()
    )
    rect_count       = total_boxes - poly_count

    print(f"  Images found  : {total_images}")
    print(f"  Annotated     : {annotated}")
    print(f"  Total boxes   : {total_boxes}")
    print(f"    Rect boxes   : {rect_count}")
    print(f"    Polygon boxes: {poly_count}")

    # Show detailed info for the first 3 annotated images
    print("\n-- Sample Annotations ------------------------------------------")
    shown = 0
    for img_path, boxes in sorted(dataset.items()):
        if not boxes:
            continue
        print(f"\n  [IMG] {os.path.basename(img_path)}  ({len(boxes)} box(es))")
        for b in boxes:
            x1, y1, x2, y2 = b.to_xyxy()
            print(f"    [{b.content_type:7s}] '{b.label}'  "
                  f"x1={x1:4d} y1={y1:4d} x2={x2:4d} y2={y2:4d}  "
                  f"({int(b.width)}×{int(b.height)} px)")
        shown += 1
        if shown >= 3:
            break

    print("\n[OK] annotation_reader.py working correctly.")

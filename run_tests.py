"""
run_tests.py
------------
Automated headless test suite for the Thermal Detection project.
Tests all modules without requiring a display window.

Usage:
    python run_tests.py
"""

import sys
import os
import time
import traceback

# Track results
RESULTS = []

def test(name):
    """Decorator to register a named test."""
    def decorator(fn):
        RESULTS.append({"name": name, "fn": fn, "status": None, "msg": ""})
        return fn
    return decorator

def run_test(entry):
    t0 = time.time()
    try:
        entry["fn"]()
        entry["status"] = "PASS"
        entry["msg"]    = f"{(time.time()-t0)*1000:.0f}ms"
    except Exception as e:
        entry["status"] = "FAIL"
        entry["msg"]    = str(e)
        entry["trace"]  = traceback.format_exc()

# ── Tests ──────────────────────────────────────────────────────────────────────

@test("Import: cv2")
def _():
    import cv2
    assert hasattr(cv2, '__version__'), "cv2 missing __version__"
    print(f"    cv2 version: {cv2.__version__}", end="")

@test("Import: torch")
def _():
    import torch
    print(f"    torch {torch.__version__} | CUDA: {torch.cuda.is_available()}", end="")

@test("Import: ultralytics YOLO")
def _():
    from ultralytics import YOLO
    print(f"    YOLO class loaded", end="")

@test("Import: numpy / matplotlib")
def _():
    import numpy as np
    import matplotlib
    print(f"    numpy {np.__version__} | matplotlib {matplotlib.__version__}", end="")

@test("CUDA device check")
def _():
    import torch
    device = "cuda" if torch.cuda.is_available() else "cpu"
    if device == "cuda":
        name = torch.cuda.get_device_name(0)
        mem  = torch.cuda.get_device_properties(0).total_memory / 1e9
        print(f"    {name} | {mem:.1f} GB VRAM", end="")
    else:
        import platform
        print(f"    CPU only ({platform.processor()[:40]})", end="")

@test("Model file exists: yolov8n.pt")
def _():
    assert os.path.exists("yolov8n.pt"), "yolov8n.pt not found in project folder"
    size = os.path.getsize("yolov8n.pt") / 1e6
    print(f"    {size:.1f} MB", end="")

@test("Model load: yolov8n.pt")
def _():
    from ultralytics import YOLO
    model = YOLO("yolov8n.pt")
    assert model is not None
    print(f"    {len(model.names)} classes", end="")

@test("Video file exists: video.mp4")
def _():
    assert os.path.exists("video.mp4"), "video.mp4 not found"
    size = os.path.getsize("video.mp4") / 1e6
    print(f"    {size:.1f} MB", end="")

@test("Video file exists: video1.mp4")
def _():
    assert os.path.exists("video1.mp4"), "video1.mp4 not found"
    size = os.path.getsize("video1.mp4") / 1e6
    print(f"    {size:.1f} MB", end="")

@test("Video capture: video.mp4 readable")
def _():
    import cv2
    cap = cv2.VideoCapture("video.mp4")
    assert cap.isOpened(), "cv2.VideoCapture failed to open video.mp4"
    ret, frame = cap.read()
    assert ret, "Could not read first frame"
    h, w = frame.shape[:2]
    fps  = cap.get(cv2.CAP_PROP_FPS)
    n    = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    cap.release()
    print(f"    {w}x{h} @ {fps:.1f}fps | {n} frames", end="")

@test("Video capture: video1.mp4 readable")
def _():
    import cv2
    cap = cv2.VideoCapture("video1.mp4")
    assert cap.isOpened()
    ret, frame = cap.read()
    assert ret
    h, w = frame.shape[:2]
    fps  = cap.get(cv2.CAP_PROP_FPS)
    n    = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    cap.release()
    print(f"    {w}x{h} @ {fps:.1f}fps | {n} frames", end="")

@test("Inference: 1 frame from video.mp4 (CPU)")
def _():
    import cv2
    from ultralytics import YOLO
    model = YOLO("yolov8n.pt")
    cap   = cv2.VideoCapture("video.mp4")
    ret, frame = cap.read()
    cap.release()
    assert ret
    t0      = time.time()
    results = model(frame, verbose=False, device="cpu")
    elapsed = (time.time() - t0) * 1000
    total   = sum(len(r.boxes) for r in results)
    print(f"    {total} detections | {elapsed:.0f}ms", end="")

@test("Inference: 1 frame from video.mp4 (GPU if available)")
def _():
    import cv2
    import torch
    from ultralytics import YOLO
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model  = YOLO("yolov8n.pt")
    model.to(device)
    cap    = cv2.VideoCapture("video.mp4")
    ret, frame = cap.read()
    cap.release()
    assert ret
    use_half = device == "cuda"
    t0       = time.time()
    results  = model(frame, verbose=False, device=device, half=use_half)
    elapsed  = (time.time() - t0) * 1000
    total    = sum(len(r.boxes) for r in results)
    print(f"    [{device.upper()}] {total} detections | {elapsed:.0f}ms", end="")

@test("Tracking: 5 frames from video.mp4")
def _():
    import cv2
    import torch
    from ultralytics import YOLO
    device   = "cuda" if torch.cuda.is_available() else "cpu"
    use_half = device == "cuda"
    model    = YOLO("yolov8n.pt")
    model.to(device)
    cap      = cv2.VideoCapture("video.mp4")
    counts   = []
    t0       = time.time()
    for _ in range(5):
        ret, frame = cap.read()
        if not ret:
            break
        results = model.track(frame, persist=True, classes=[0],
                               device=device, half=use_half,
                               imgsz=480, verbose=False)
        counts.append(sum(len(r.boxes) for r in results))
    elapsed = (time.time() - t0) * 1000
    cap.release()
    print(f"    detections per frame: {counts} | {elapsed:.0f}ms total", end="")

@test("Thermal colormap: apply hot colormap to a frame")
def _():
    import cv2
    import numpy as np
    cap  = cv2.VideoCapture("video.mp4")
    ret, frame = cap.read()
    cap.release()
    assert ret
    gray    = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    thermal = cv2.applyColorMap(gray, cv2.COLORMAP_HOT)
    assert thermal.shape == frame.shape, "Colormap output shape mismatch"
    print(f"    {thermal.shape} OK", end="")

@test("Thermal colormap: all 5 colormaps")
def _():
    import cv2
    import numpy as np
    cmaps = {
        "hot":     cv2.COLORMAP_HOT,
        "inferno": cv2.COLORMAP_INFERNO,
        "jet":     cv2.COLORMAP_JET,
        "cool":    cv2.COLORMAP_COOL,
        "gray":    None,
    }
    cap  = cv2.VideoCapture("video.mp4")
    ret, frame = cap.read()
    cap.release()
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    for name, cmap in cmaps.items():
        if cmap is not None:
            out = cv2.applyColorMap(gray, cmap)
        else:
            out = cv2.cvtColor(gray, cv2.COLOR_GRAY2BGR)
        assert out.shape[2] == 3, f"{name}: bad channels"
    print(f"    all 5 OK", end="")

@test("annotation_reader: module import")
def _():
    from annotation_reader import load_annotations, load_annotations_for_image, scan_dataset, BoundingBox
    print(f"    imported OK", end="")

@test("annotation_reader: parse single JSON")
def _():
    from annotation_reader import load_annotations
    path  = os.path.join("thermal_dataset", "human", "img4.json")
    assert os.path.exists(path), f"Test JSON not found: {path}"
    boxes = load_annotations(path)
    assert len(boxes) == 3, f"Expected 3 boxes in img4.json, got {len(boxes)}"
    assert all(b.width > 0 and b.height > 0 for b in boxes), "Box with zero size"
    print(f"    {len(boxes)} boxes parsed | types: {[b.content_type for b in boxes]}", end="")

@test("annotation_reader: scan full human/ folder")
def _():
    from annotation_reader import scan_dataset
    folder  = os.path.join("thermal_dataset", "human")
    dataset = scan_dataset(folder)
    total   = sum(len(v) for v in dataset.values())
    ann     = sum(1 for v in dataset.values() if v)
    assert total > 0, "No annotations found"
    print(f"    {len(dataset)} images | {ann} annotated | {total} boxes", end="")

@test("annotation_reader: scan 'not human'/ folder")
def _():
    from annotation_reader import scan_dataset
    folder  = os.path.join("thermal_dataset", "not human")
    dataset = scan_dataset(folder)
    total   = sum(len(v) for v in dataset.values())
    print(f"    {len(dataset)} images | {total} boxes", end="")

@test("annotation_reader: BoundingBox YOLO export")
def _():
    from annotation_reader import load_annotations
    path  = os.path.join("thermal_dataset", "human", "img4.json")
    boxes = load_annotations(path)
    cx, cy, w, h = boxes[0].to_yolo(img_w=1280, img_h=1024)
    assert 0 <= cx <= 1 and 0 <= cy <= 1, "YOLO coords out of range"
    assert 0 <  w  <= 1 and 0 <  h  <= 1, "YOLO size out of range"
    print(f"    cx={cx:.3f} cy={cy:.3f} w={w:.3f} h={h:.3f}", end="")

@test("object_detection.py: syntax")
def _():
    import py_compile
    py_compile.compile("object_detection.py", doraise=True)
    print(f"    OK", end="")

@test("human_detection.py: syntax")
def _():
    import py_compile
    py_compile.compile("human_detection.py", doraise=True)
    print(f"    OK", end="")

@test("video_tracking.py: syntax")
def _():
    import py_compile
    py_compile.compile("video_tracking.py", doraise=True)
    print(f"    OK", end="")

@test("view_thermal.py: syntax")
def _():
    import py_compile
    py_compile.compile("view_thermal.py", doraise=True)
    print(f"    OK", end="")

@test("thermal_detect.py: syntax")
def _():
    import py_compile
    py_compile.compile("thermal_detect.py", doraise=True)
    print(f"    OK", end="")

@test("thermal_detect.py: headless image inference")
def _():
    """Run thermal_detect pipeline on 1 frame without opening any window."""
    import cv2
    import torch
    import numpy as np
    from ultralytics import YOLO

    device   = "cuda" if torch.cuda.is_available() else "cpu"
    use_half = device == "cuda"
    model    = YOLO("yolov8n.pt")
    model.to(device)

    cap  = cv2.VideoCapture("video.mp4")
    ret, frame = cap.read()
    cap.release()
    assert ret

    # Thermal colormap
    gray    = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    thermal = cv2.applyColorMap(gray, cv2.COLORMAP_INFERNO)

    # Inference (persons only)
    results = model(thermal, classes=[0], device=device,
                    half=use_half, conf=0.40, verbose=False)
    total   = sum(len(r.boxes) for r in results)

    # Draw boxes
    for r in results:
        for box in r.boxes:
            x1, y1, x2, y2 = map(int, box.xyxy[0])
            cv2.rectangle(thermal, (x1, y1), (x2, y2), (0, 100, 255), 2)

    assert thermal.shape[2] == 3
    print(f"    [{device.upper()}] {total} persons detected on thermal frame", end="")

# ── Runner ─────────────────────────────────────────────────────────────────────
if __name__ == "__main__":
    W = 60
    print("\n" + "=" * (W + 30))
    print("  THERMAL DETECTION PROJECT — TEST SUITE")
    print("=" * (W + 30))

    passed = failed = 0
    for entry in RESULTS:
        label = f"  {entry['name']}"
        print(f"{label:<{W}}", end="  ", flush=True)
        run_test(entry)
        status = entry["status"]
        extra  = entry.get("msg", "")
        if status == "PASS":
            print(f"  [PASS]  {extra}")
            passed += 1
        else:
            print(f"  [FAIL]  {extra}")
            failed += 1

    print("=" * (W + 30))
    print(f"  Results: {passed} passed, {failed} failed  ({passed + failed} total)")
    print("=" * (W + 30))

    if failed > 0:
        print("\n-- FAILURE DETAILS --")
        for entry in RESULTS:
            if entry["status"] == "FAIL":
                print(f"\n  [{entry['name']}]")
                print(f"  {entry.get('trace', entry['msg'])}")
        sys.exit(1)
    else:
        print("\n  All tests passed!")
        sys.exit(0)

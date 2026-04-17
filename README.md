# 🌡️ Thermal Human Detection & Tracking System

> Real-time human detection, object detection, and multi-target tracking system powered by **YOLOv8** and **OpenCV**, with full thermal camera support, annotation browsing, and GPU acceleration.

---

## 🖼️ Results Gallery

### 🔍 Human Detection
![Human Detection Result](demo_images/demo_human_detection.jpg)

### 📦 Object Detection
![Object Detection Result](demo_images/demo_object_detection.jpg)

### 🎯 GPU Multi-Person Tracking (ByteTrack)
![Tracking Result](demo_images/demo_tracking.jpg)

### 🌡️ Thermal Detection — HOT Colormap
![Thermal Hot](demo_images/demo_thermal_hot.jpg)

### 🌡️ Thermal Detection — INFERNO Colormap
![Thermal Inferno](demo_images/demo_thermal_inferno.jpg)

### 🌡️ Thermal Detection — JET Colormap
![Thermal Jet](demo_images/demo_thermal_jet.jpg)

### 🖼️ Thermal Dataset Viewer with Ground-Truth Annotations
![Thermal Viewer](demo_images/demo_thermal_viewer.jpg)

### 📋 Annotation Reader — Multi-Person Bounding Boxes
![Annotations](demo_images/demo_annotations.jpg)

---

## 📌 Project Description

This project provides a complete pipeline for **detecting and tracking humans** in both standard and **thermal infrared video feeds**. It is built on top of Ultralytics YOLOv8 and OpenCV, and is designed to work with custom-annotated thermal datasets.

### What It Does

| Feature | Description |
|---|---|
| 🔍 **Human Detection** | Detects persons in real-time from a webcam or video file |
| 📦 **Object Detection** | Detects 80 COCO classes; flags risky objects (knife, scissors, backpack) in red |
| 🎯 **Multi-Person Tracking** | Tracks individuals across video frames with unique IDs using ByteTrack |
| 🌡️ **Thermal Detection** | Applies thermal colormaps (hot, inferno, jet) before inference with a threat-level HUD |
| 🖼️ **Thermal Dataset Viewer** | Keyboard-navigable browser for your annotated thermal image dataset |
| 📋 **Annotation Reader** | Parses custom JSON annotation files into bounding boxes (with YOLO format export) |

### Tested Hardware

| Component | Details |
|---|---|
| GPU | NVIDIA GeForce RTX 4060 Laptop GPU (8.6 GB VRAM) |
| CUDA | 12.1 |
| PyTorch | 2.5.1+cu121 |
| OpenCV | 4.13.0 |
| Python | 3.10 |

---

## 📁 Project Structure

```
project/
│
├── 📄 human_detection.py     # Real-time human (person) detection
├── 📄 object_detection.py    # Multi-class object detection with risk flags
├── 📄 video_tracking.py      # GPU-accelerated multi-person tracking
├── 📄 thermal_detect.py      # Unified thermal detection pipeline
├── 📄 view_thermal.py        # Thermal dataset image browser
├── 📄 annotation_reader.py   # JSON annotation parser utility
├── 📄 run_tests.py           # Automated headless test suite (27 tests)
├── 📄 generate_demo_images.py# Generates result screenshots for README
├── 📄 camera_test.py         # Quick camera connectivity test
├── 📄 test.py                # Import/dependency version check
├── 📄 requirements.txt       # Python dependencies
│
├── 🤖 yolov8n.pt             # YOLOv8 Nano model weights (6.5 MB)
├── 🎥 video.mp4              # Sample video (1280×720 @ 30fps, 3210 frames)
├── 🎥 video1.mp4             # Sample video (640×352 @ 30fps, 2959 frames)
│
├── 📂 demo_images/           # Result screenshots (auto-generated)
│
├── 📂 thermal_dataset/
│   ├── 📂 human/             # 211 thermal images with human annotations
│   └── 📂 not human/         # 199 thermal images (non-human scenes)
│
├── 📂 env/                   # Python virtual environment (CPU)
└── 📂 gpu_env/               # Python virtual environment (CUDA/GPU) ← USE THIS
```

---

## ⚙️ Requirements

### Python Version
- **Python 3.10** (recommended)

### Core Dependencies

```
ultralytics>=8.0.0       # YOLOv8 — detection, tracking, export
opencv-python>=4.8.0     # Video capture, image processing, drawing
torch>=2.0.0             # PyTorch deep learning backend
torchvision>=0.15.0      # Required by ultralytics
numpy>=1.24.0            # Array operations
matplotlib>=3.7.0        # Colormap support
```

### GPU Support (Recommended)
For CUDA-accelerated inference (RTX 4060 or any CUDA GPU):
```bash
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu121
```

---

## 🚀 Setup — Step by Step

### Step 1 — Open the Project Folder

Open a terminal (PowerShell or CMD) and navigate to the project folder:
```powershell
cd "C:\Users\garg2\Desktop\Thermal Human Detection & Tracking System"
```

---

### Step 2 — Activate the GPU Virtual Environment

The project uses a pre-configured `gpu_env` with all dependencies:
```powershell
.\gpu_env\Scripts\activate
```

You should see `(gpu_env)` in your terminal prompt.

> ⚠️ If `gpu_env` is not set up, create it manually — see **Manual Setup** below.

---

### Step 3 — Verify Dependencies

Run the dependency check to confirm everything is installed:
```powershell
python test.py
```

✅ Expected output:
```
OpenCV: 4.13.0
Torch: 2.5.1+cu121
Matplotlib: 3.10.8
All good!
```

---

### Step 4 — Run the Automated Test Suite

Run all 27 automated tests (no display window required):
```powershell
python run_tests.py
```

✅ Expected output:
```
Results: 27 passed, 0 failed  (27 total)
All tests passed!
```

---

## ▶️ Usage — Running Each Script

### 🔍 Human Detection (Webcam or Video)

Detects persons in real-time with FPS counter, confidence score, and person count overlay.

![Human Detection](demo_images/demo_human_detection.jpg)

```powershell
# From webcam (default camera)
python human_detection.py --source 0

# From video file
python human_detection.py --source video.mp4

# With custom confidence threshold
python human_detection.py --source video.mp4 --conf 0.5
```

| Argument | Default | Description |
|---|---|---|
| `--source` | `0` | Camera index or video file path |
| `--model` | `yolov8n.pt` | YOLOv8 weights |
| `--conf` | `0.45` | Confidence threshold (0–1) |

**Controls:** Press `Q` to quit

---

### 📦 Object Detection (All Classes + Risk Flags)

Detects all 80 COCO classes. Highlights risky objects (knife, scissors, backpack) in **red**.

![Object Detection](demo_images/demo_object_detection.jpg)

```powershell
# From webcam
python object_detection.py

# From video with lower threshold
python object_detection.py --source video1.mp4 --conf 0.4
```

| Argument | Default | Description |
|---|---|---|
| `--source` | `0` | Camera index or video file path |
| `--conf` | `0.45` | Confidence threshold |

**Controls:** Press `Q` to quit

---

### 🎯 GPU Human Tracking (ByteTrack)

Tracks each person across frames with a persistent unique ID and per-track color coding.

![Tracking](demo_images/demo_tracking.jpg)

```powershell
# Default video
python video_tracking.py

# Custom video with higher resolution
python video_tracking.py --video video1.mp4 --conf 0.35 --imgsz 640
```

| Argument | Default | Description |
|---|---|---|
| `--video` | `video.mp4` | Path to input video |
| `--conf` | `0.40` | Confidence threshold |
| `--imgsz` | `480` | Inference image size (larger = more accurate, slower) |

**Controls:** Press `Q` to quit

---

### 🌡️ Thermal Detection Pipeline

Applies a thermal colormap to video frames before running YOLO inference.
Includes a real-time threat-level HUD (CLEAR / LOW / MEDIUM / HIGH).

| HOT Colormap | INFERNO Colormap | JET Colormap |
|---|---|---|
| ![HOT](demo_images/demo_thermal_hot.jpg) | ![INFERNO](demo_images/demo_thermal_inferno.jpg) | ![JET](demo_images/demo_thermal_jet.jpg) |

```powershell
# Detection mode (inferno colormap)
python thermal_detect.py --source video.mp4 --cmap inferno

# Tracking mode (hot colormap)
python thermal_detect.py --source video.mp4 --track --cmap hot

# All-object detection mode
python thermal_detect.py --source video.mp4 --mode all --cmap jet

# On a single thermal image
python thermal_detect.py --source thermal_dataset/human/img1.jpeg --cmap hot

# From webcam
python thermal_detect.py --source 0 --track --cmap inferno
```

| Argument | Default | Options | Description |
|---|---|---|---|
| `--source` | `video.mp4` | path / `0` | Input source |
| `--mode` | `human` | `human` / `all` | Detection targets |
| `--cmap` | `hot` | `hot inferno jet cool gray` | Thermal colormap |
| `--conf` | `0.40` | 0–1 | Confidence threshold |
| `--track` | off | flag | Enable ByteTrack tracking |
| `--imgsz` | `640` | int | Inference resolution |

**Threat Level HUD:**
- 🟢 **CLEAR** — no detections
- 🟢 **LOW** — 1–2 persons
- 🟡 **MEDIUM** — 3–5 persons
- 🔴 **HIGH** — 6+ persons

**Controls:** Press `Q` to quit

---

### 🖼️ Thermal Dataset Viewer

Browse all annotated thermal images with keyboard navigation.
Annotation bounding boxes from JSON files are rendered automatically.

![Thermal Viewer](demo_images/demo_thermal_viewer.jpg)

```powershell
# Browse human images (hot colormap)
python view_thermal.py --folder thermal_dataset/human --cmap hot

# Browse non-human images (inferno)
python view_thermal.py --folder "thermal_dataset/not human" --cmap inferno
```

**Controls:**

| Key | Action |
|---|---|
| `N` or `→` | Next image |
| `P` or `←` | Previous image |
| `Q` or `Esc` | Quit |

---

### 📋 Annotation Reader

Parses the custom JSON annotation format from the thermal dataset.
Returns typed `BoundingBox` objects with YOLO-format export support.

![Annotations](demo_images/demo_annotations.jpg)

```powershell
# Standalone test (prints dataset stats)
python annotation_reader.py
```

```python
# Use as a module in your own scripts
from annotation_reader import load_annotations_for_image, scan_dataset

# Load boxes for one image
boxes = load_annotations_for_image("thermal_dataset/human/img4.jpeg")
for b in boxes:
    print(b.label, b.to_xyxy())              # pixel coords (x1,y1,x2,y2)
    print(b.to_yolo(img_w=1280, img_h=720))  # YOLO normalized (cx,cy,w,h)

# Scan entire folder
dataset = scan_dataset("thermal_dataset/human")
print(f"{len(dataset)} images scanned")
```

**Dataset stats (from annotation_reader.py):**
```
Images found  : 211
Annotated     : 209
Total boxes   : 440
  Rect boxes  : 233
  Polygon boxes: 207
```

---

### 📷 Camera Test

Quick sanity check to verify your webcam is working:
```powershell
python camera_test.py
```

---

## 🛠️ Manual Setup (if gpu_env is missing)

```powershell
# 1. Create a new virtual environment
python -m venv gpu_env

# 2. Activate it
.\gpu_env\Scripts\activate

# 3. Install CPU dependencies
pip install -r requirements.txt

# 4. (Optional) Upgrade to GPU/CUDA PyTorch
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu121

# 5. Verify
python test.py
```

---

## 🐛 Troubleshooting

| Problem | Fix |
|---|---|
| `ModuleNotFoundError: No module named 'cv2'` | Activate `gpu_env`: `.\gpu_env\Scripts\activate` |
| `No module named 'torch'` | Same — use `gpu_env`, not the system Python |
| `CUDA not available` | Install CUDA PyTorch: `pip install torch --index-url https://download.pytorch.org/whl/cu121` |
| `Model file not found: yolov8n.pt` | Run from inside the project folder, or pass `--model path/to/yolov8n.pt` |
| `Could not open source: video.mp4` | Video must be in the same folder as the script, or pass the full path |
| `half=True` crash on CPU | Already fixed — scripts auto-detect CUDA and disable FP16 on CPU |
| Low detection accuracy on thermal images | YOLOv8 is trained on RGB data. For better accuracy, fine-tune on the thermal dataset |
| Demo images not showing in README | Run `python generate_demo_images.py` first to re-generate the `demo_images/` folder |

---

## 📦 Dataset Details

| Folder | Images | Annotated | Bounding Boxes |
|---|---|---|---|
| `thermal_dataset/human/` | 211 | 209 | 440 (233 rect + 207 polygon) |
| `thermal_dataset/not human/` | 199 | — | 212 |

**Annotation Format:** Custom JSON with `rectMask` (bounding box) + `content` (polygon points).
The `annotation_reader.py` module handles full parsing of this format.

---

## 📄 License

This project is for educational and research purposes.
YOLOv8 is © Ultralytics — see [ultralytics.com/license](https://ultralytics.com/license).

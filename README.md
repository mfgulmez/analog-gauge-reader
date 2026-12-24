# Analog Pressure Gauge Reader

A PyQt6 desktop application for reading analog manometer (pressure gauge) values from live camera feeds or uploaded images using dual YOLOv8 models and EasyOCR.

---

## ✨ Features & Pipeline

- **Live Camera & Image Upload:** Capture frames from connected cameras or upload `PNG`, `JPG`, `JPEG`, or `BMP` images via the PyQt6 UI (`App.py`), with inference running asynchronously in a background `QThread`.
- **Preprocessing (`model.py`):** Resizes and letterbox-pads frames to `640×640`, generating a CLAHE contrast-enhanced image for YOLO detection and a clean padded image for OCR.
- **Dual-YOLO + EasyOCR:** Detects the gauge plate, needle pivot/tip, min/max markers, and scale numbers (`conf=0.15`, `iou=0.5`, OCR on number detections with `conf > 0.4`).
- **Perspective Rectification & Regression:** Fits an ellipse to detected OCR number centers (`>= 5` points) to correct perspective distortion, then performs robust linear regression and snaps endpoints to standard gauge ranges to compute `Bar`, `Min`, and `Max`.

---

## 🔬 How the Algorithm Works

The reading pipeline in `model.py` (`preprocess_frame` and `evaluate_predictions`) combines dual-model object detection, OCR, geometric perspective correction, and robust linear regression:

1. **Preprocessing (`preprocess_frame`)**
   - Resizes the input frame while preserving aspect ratio and applies letterbox padding (`(114, 114, 114)`) to `640×640`.
   - Produces a **clean** padded frame (for OCR and overlay rendering) and a **contrast-enhanced** frame using CLAHE (`clipLimit=3.0`, `tileGridSize=(8, 8)`) on the LAB L-channel (for YOLO inference).

2. **Dual-YOLO Detection (`App.py` → `evaluate_predictions`)**
   - Runs both YOLOv8 models on the enhanced frame (`conf=0.15`, `iou=0.5`).
   - The **primary model** detects the gauge plate (`class 1`), scale number boxes (`class 4`, filtered at `conf > 0.4`), and needle tip (`class 5`).
   - The **secondary model** detects the needle pivot/base (`class 0`), max marker (`class 1`), min marker (`class 2`), and needle tip (`class 3`), filtering base/tip candidates inside the detected plate bounds when available.
   - If min/max markers are missing, the lowest and highest OCR number positions are used as fallbacks.

3. **Scale Number OCR (`extract_ocr`)**
   - Crops each detected number region from the clean frame, upscales by `2×` (`INTER_CUBIC`), converts to grayscale, and applies Otsu binarization.
   - Extracts numeric values with `EasyOCR` (`['en']`), normalizing commas and dash-like characters (`~`, `"`, `—`).

4. **Ellipse-Based Perspective Rectification (`rectify_points`)**
   - When at least 5 OCR number centers are detected, fits an ellipse (`cv2.fitEllipse`) to estimate perspective tilt.
   - Applies two sanity checks before rectifying: the ellipse center must lie within `25%` of the average radius from the needle pivot, and the aspect ratio (`minor_axis / major_axis`) must be `<= 0.8`.
   - Un-warps the needle tip, min/max markers, and OCR centers around the pivot by rotating into the ellipse frame, scaling the minor axis by `major_axis / minor_axis`, and rotating back.

5. **Angle Normalization & Robust Calibration (`midpoint_correction`)**
   - Converts rectified points into `[0°, 360°)` angles around the needle pivot (`calculate_angle`), automatically detecting and handling reflex/counter-clockwise scales.
   - Fits `value = slope * angle + intercept` using `robust_linear_fit` (pairwise median slope and median intercept to reject OCR outliers, followed by `np.polyfit` on inliers).
   - Extrapolates start/end scale values and snaps them to standard gauge ranges (`snap_to_standard_range`).

6. **Pressure Interpolation (`angle_to_pressure`)**
   - Computes the needle tip's angle relative to the start angle (with wrap-around handling near the start/end boundary) and linearly interpolates:
     `pressure = (angle / angleCover) * (ocrMax - ocrMin) + ocrMin`

---

## 📦 Requirements

Install Python dependencies:

```bash
pip install -r requirements.txt
```

<details>
<summary>📄 requirements.txt</summary>

```
opencv-python==4.10.0.84
numpy==1.26.4
openpyxl==3.1.4
easyocr==1.7.1
PyQt6==6.9.1
ultralytics==8.3.83
```

</details>

> **Note on GPU & First Run:** `easyocr.Reader(['en'], gpu=True)` is enabled by default in `model.py` (falls back to CPU if CUDA is unavailable) and will download EasyOCR's English model weights on first launch.

---

## 🔧 FFmpeg (Optional — Windows Camera Discovery)

`App.py` uses FFmpeg (`ffmpeg -list_devices true -f dshow -i dummy`) solely to **enumerate connected cameras on Windows** (`dshow`). Image upload (`Upload Image`) works without FFmpeg, and live camera discovery via `dshow` is Windows-only.

1. Download from https://ffmpeg.org/download.html or [gyan.dev builds](https://www.gyan.dev/ffmpeg/builds/)
2. Extract to e.g. `C:\ffmpeg` and add `C:\ffmpeg\bin` to your **System PATH**
3. Verify installation:

```bash
ffmpeg -version
```

---

## 🧠 Models (Bring Your Own Weights)

Pre-trained `.pt` weights are not included in this repository. Train your own YOLOv8 models on your manometer dataset and place them in `resources/models/`:

- `resources/models/best-kaggle-1.2k.pt` (**Primary model**)
  - `1`: Gauge plate / dial region
  - `4`: Scale number region (cropped and passed to EasyOCR)
  - `5`: Needle tip
- `resources/models/best-kaggle-17k-v2.pt` (**Secondary model**)
  - `0`: Needle base / pivot
  - `1`: Max scale marker
  - `2`: Min scale marker
  - `3`: Needle tip

---

## 🚀 Running the App

Make sure dependencies are installed, then run the app:

```bash
python App.py
```

Or install as an editable package and use the console entry point defined in `setup.py`:

```bash
pip install -e .
manometer-app
```

---

## 🧪 Accuracy Testing

`test.py` provides `GaugeTester` to benchmark predictions against a `GROUND_TRUTH` dictionary and export failure debug images plus `accuracy_report.xlsx` into `test_results/`. It additionally requires `pandas` and `colorama`:

```bash
pip install pandas colorama
python test.py
```

---

## 🛠 Packaging into Executable

You can create a standalone executable using **PyInstaller**:

```bash
pip install pyinstaller
pyinstaller --noconfirm --windowed --add-data "resources;resources" App.py
```

- The `.exe` will be in the `dist/` folder.
- If you're on Linux/macOS, replace `;` with `:` in the `--add-data` option.

---

## 📁 Project Structure

```
ManometerApp/
├── App.py               # PyQt6 GUI and camera/upload entry point
├── model.py             # Preprocessing, YOLO evaluation, OCR, and angle math
├── test.py              # Ground-truth accuracy evaluation and Excel reporting
├── setup.py             # Package configuration and console script
├── requirements.txt     # Pinned Python dependencies
├── LICENSE              # AGPL-3.0 license
└── resources/           # Local models and images (ignored in Git)
```

---

## 🧾 License

This project is licensed under the **GNU Affero General Public License v3.0 (AGPL-3.0)** — see the [LICENSE](LICENSE) file for details.



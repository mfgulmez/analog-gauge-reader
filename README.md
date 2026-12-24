# Analog Pressure Gauge Reader

A PyQt6 desktop application for reading analog manometer (pressure gauge) values from live camera feeds or uploaded images using dual YOLOv8 models and EasyOCR.

---

## ✨ Features & Pipeline

- **Live Camera & Image Upload:** Capture frames from connected cameras or upload `PNG`, `JPG`, `JPEG`, or `BMP` images via the PyQt6 UI (`App.py`), with inference running asynchronously in a background `QThread`.
- **Preprocessing (`model.py`):** Resizes and letterbox-pads frames to `640×640`, generating a CLAHE contrast-enhanced image for YOLO detection and a clean padded image for OCR.
- **Dual-YOLO + EasyOCR:** Detects the gauge plate, needle pivot/tip, min/max markers, and scale numbers (`conf=0.15`, `iou=0.5`, OCR on number detections with `conf > 0.4`).
- **Perspective Rectification & Regression:** Fits an ellipse to detected OCR number centers (`>= 5` points) to correct perspective distortion, then performs robust linear regression and snaps endpoints to standard gauge ranges to compute `Bar`, `Min`, and `Max`.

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



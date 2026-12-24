import sys
import time
import os
import cv2
import subprocess
import shutil
import re
import logging

from PyQt6.QtWidgets import (QApplication, QWidget, QLabel, QPushButton,
                             QVBoxLayout, QHBoxLayout, QFileDialog, QComboBox)
from PyQt6.QtCore import QTimer, Qt, QThread, pyqtSignal
from PyQt6.QtGui import QImage, QPixmap
from ultralytics import YOLO
from model import preprocess_frame, evaluate_predictions

# --- LOGGING SETUP ---
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s',
    handlers=[logging.StreamHandler(sys.stdout)]
)
logger = logging.getLogger("GaugeApp")

class DetectionWorker(QThread):
    result_ready = pyqtSignal(object, object, object, object, float)

    def __init__(self, model, alt_model, frame):
        super().__init__()
        self.model = model
        self.alt_model = alt_model
        self.frame = frame

    def run(self):
            start_time = time.time()
            logger.info("Worker: Starting inference pipeline...")

            # 1. Preprocess
            clean_frame, enhanced_frame = preprocess_frame(self.frame.copy())
            
            # 2. Inference 
            # Added conf=0.15 to catch faint objects
            logger.info("Worker: Running YOLO models on ENHANCED frame...")
            results = self.model.predict(enhanced_frame, iou=0.5, conf=0.15, verbose=False)[0].boxes
            alt_results = self.alt_model.predict(enhanced_frame, iou=0.5, conf=0.15, verbose=False)[0].boxes
            
            logger.info(f"Worker: Inference done. Main detections: {len(results)}, Alt detections: {len(alt_results)}")

            # 3. Evaluation
            logger.info("Worker: Evaluating predictions and running OCR on CLEAN frame...")
            bar, min_val, max_val = evaluate_predictions(clean_frame, results, alt_results)
            
            elapsed = time.time() - start_time
            logger.info(f"Worker: Pipeline finished in {elapsed:.2f}s. Result: Bar={bar}")

            self.result_ready.emit(clean_frame, bar, min_val, max_val, elapsed)

class GaugeApp(QWidget):

    def __init__(self):
        super().__init__()
        self.setWindowTitle("Pressure Gauge Detector")
        self.setFixedSize(720, 790)
        
        # Modern styling matching dark theme portfolio standards
        self.setStyleSheet("""
            QWidget {
                background-color: #0f172a;
                color: #f8fafc;
                font-family: 'Segoe UI', -apple-system, sans-serif;
            }
            QPushButton {
                background-color: #2563eb;
                color: #ffffff;
                border: 1px solid #3b82f6;
                border-radius: 6px;
                padding: 9px 18px;
                font-weight: 600;
                font-size: 13px;
            }
            QPushButton:hover {
                background-color: #1d4ed8;
            }
            QPushButton:disabled {
                background-color: #1e293b;
                color: #64748b;
                border: 1px solid #334155;
            }
            QComboBox {
                background-color: #1e293b;
                color: #f8fafc;
                border: 1px solid #334155;
                border-radius: 6px;
                padding: 7px 14px;
                font-size: 13px;
            }
            QComboBox QAbstractItemView {
                background-color: #1e293b;
                color: #f8fafc;
                selection-background-color: #2563eb;
            }
        """)
        
        logger.info("App: Initializing Application...")

        # Load YOLO models
        self.model = None
        self.alt_model = None
        script_dir = os.path.dirname(os.path.realpath(__file__))
        model_path = os.path.join(script_dir, "resources", "models", "best-kaggle-1.2k.pt")
        alt_model_path = os.path.join(script_dir, "resources", "models", "best-kaggle-17k-v2.pt")
        
        logger.info(f"App: Loading models from {model_path}...")
        try:
            self.model = YOLO(model_path)
            self.alt_model = YOLO(alt_model_path)
            logger.info("App: Models loaded successfully.")
        except Exception as e:
            logger.error(f"App: Failed to load models: {e}")

        # Initialize UI Elements
        self.video_label = QLabel("Video Feed")
        self.video_label.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.video_label.setFixedSize(640, 640)
        self.video_label.setStyleSheet("""
            background-color: #1e293b;
            border: 2px dashed #475569;
            border-radius: 10px;
            color: #94a3b8;
            font-size: 16px;
            font-weight: 500;
        """)

        self.result_label = QLabel("Bar: N/A  |  Min: N/A  |  Max: N/A")
        self.result_label.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.result_label.setStyleSheet("""
            font-size: 14px;
            font-weight: 600;
            color: #38bdf8;
            background-color: #1e293b;
            border: 1px solid #334155;
            border-radius: 8px;
            padding: 8px;
        """)

        self.capture_button = QPushButton("Capture")
        self.upload_button = QPushButton("Upload Image")
        self.camera_box = QComboBox()
        self.camera_box.setPlaceholderText("Select Camera...")
        
        self.available_cameras = self.list_cameras()
        for idx, name in self.available_cameras:
            self.camera_box.addItem(name, idx)

        self.capture_button.setEnabled(False)

        self.upload_button.clicked.connect(self.upload_image)
        self.camera_box.currentIndexChanged.connect(self.change_camera)
        self.capture_button.clicked.connect(self.capture_frame)

        btn_layout = QHBoxLayout()
        btn_layout.addWidget(self.capture_button)
        btn_layout.addWidget(self.upload_button)
        btn_layout.addWidget(self.camera_box)

        main_layout = QVBoxLayout()
        main_layout.addWidget(self.video_label, alignment=Qt.AlignmentFlag.AlignCenter)
        main_layout.addLayout(btn_layout)
        main_layout.addWidget(self.result_label)
        self.setLayout(main_layout)

        self.cap = None
        self.timer = QTimer()
        self.timer.timeout.connect(self.update_frame)
        self.current_frame = None

        if self.available_cameras:
            self.camera_box.setCurrentIndex(-1)
        else:
            self.video_label.setText("No cameras found.")
            self.camera_box.setEnabled(False)
            logger.warning("App: No cameras detected via FFmpeg.")

    def update_frame(self):
        if self.cap and self.cap.isOpened():
            ret, frame = self.cap.read()
            if ret:
                self.current_frame = frame
                self.display_image(frame)

    def display_image(self, frame):
        rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        h, w, ch = rgb_frame.shape
        bytes_per_line = ch * w
        qimg = QImage(rgb_frame.data, w, h, bytes_per_line, QImage.Format.Format_RGB888)
        pixmap = QPixmap.fromImage(qimg)
        scaled_pix = pixmap.scaled(self.video_label.size(), Qt.AspectRatioMode.KeepAspectRatio, Qt.TransformationMode.SmoothTransformation)
        self.video_label.setPixmap(scaled_pix)

    def set_ui_busy(self, busy=True):
        self.capture_button.setEnabled(not busy)
        self.upload_button.setEnabled(not busy)
        self.camera_box.setEnabled(not busy)
        if busy:
            self.result_label.setText("Processing... Please wait.")

    def capture_frame(self):
        if self.current_frame is not None:
            logger.info("App: Capture button clicked.")
            self.start_inference(self.current_frame)

    def upload_image(self):
        logger.info("App: Upload button clicked.")
        self.timer.stop()
        if self.cap:
            self.cap.release()
            self.cap = None
        
        file_path, _ = QFileDialog.getOpenFileName(
            self, "Open Image", "resources/images/uploads", 
            "Images (*.png *.jpg *.jpeg *.bmp)"
        )

        if file_path:
            logger.info(f"App: Image selected: {file_path}")
            frame = cv2.imread(file_path)
            if frame is not None:
                self.start_inference(frame)
            else:
                logger.error("App: Failed to read image file.")

        self.camera_box.setCurrentIndex(-1)

    def start_inference(self, frame):
        if self.model is None or self.alt_model is None:
            logger.error("App: Inference aborted because models failed to load.")
            self.result_label.setText("Error: Detection models not loaded.")
            return
        self.set_ui_busy(True)
        logger.info(f"App: Starting worker thread. Frame shape: {frame.shape}")
        self.worker = DetectionWorker(self.model, self.alt_model, frame)
        self.worker.result_ready.connect(self.handle_results)
        self.worker.finished.connect(self.worker.deleteLater)
        self.worker.start()

    def handle_results(self, processed_frame, bar, min_val, max_val, elapsed):
        logger.info(f"App: Results received. Bar: {bar}, Min: {min_val}, Max: {max_val}")
        self.display_image(processed_frame)
        if bar is not None:
            self.result_label.setStyleSheet(
                "font-size: 15px; font-weight: bold; color: #10b981; background-color: #1e293b; border: 1px solid #059669; border-radius: 8px; padding: 8px;"
            )
            self.result_label.setText(
                f"Bar: {bar:.3f}  |  Min: {min_val}  |  Max: {max_val}  |  Time: {elapsed:.2f}s"
            )
        else:
            self.result_label.setStyleSheet(
                "font-size: 14px; font-weight: bold; color: #ef4444; background-color: #1e293b; border: 1px solid #dc2626; border-radius: 8px; padding: 8px;"
            )
            self.result_label.setText(f"Detection failed. Time: {elapsed:.2f}s")

        self.set_ui_busy(False)
        if self.cap is not None:
            self.capture_button.setEnabled(True)
        else:
            self.capture_button.setEnabled(False)

    def change_camera(self, index):
        if index < 0 or index >= len(self.available_cameras):
            return
        if self.cap:
            self.cap.release()
            self.cap = None

        selected_index = self.available_cameras[index][0]
        name = self.available_cameras[index][1]
        logger.info(f"App: Switching to camera index {selected_index} ({name})")
        
        self.cap = cv2.VideoCapture(selected_index)
        self.timer.start(10)
        self.capture_button.setEnabled(True)
        self.result_label.setText("Camera feed active.")

    @staticmethod
    def list_cameras():
        try:
            ffmpeg_path = shutil.which("ffmpeg", path=os.environ.get("PATH", ""))
            if not ffmpeg_path:
                logger.warning("App: FFmpeg executable not found in PATH.")
                return []
            logger.info("App: Scanning for cameras via FFmpeg...")
            result = subprocess.run(
                [ffmpeg_path, '-list_devices', 'true', '-f', 'dshow', '-i', 'dummy'],
                stderr=subprocess.PIPE, stdout=subprocess.PIPE, text=True, timeout=5
            )
            output = result.stderr
            camera_names = []
            pattern = re.compile(r'\[dshow @ .*?\] "(.+?)" \(video\)')
            matches = pattern.findall(output)
            for idx, name in enumerate(matches):
                camera_names.append((idx, name))
            logger.info(f"App: Found {len(camera_names)} cameras: {camera_names}")
            return camera_names
        except Exception as e:
            logger.error(f"App: FFmpeg error: {e}")
            return []

if __name__ == "__main__":
    app = QApplication(sys.argv)
    window = GaugeApp()
    window.show()
    sys.exit(app.exec())
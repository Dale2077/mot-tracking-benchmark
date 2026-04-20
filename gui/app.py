"""
GUI application for multi-object tracking visualization.

Built with PySide6, supports:
  - Sequence selection from MOT17 dataset
  - Tracker selection (SORT / DeepSORT / ByteTrack)
  - Detector selection (MOT17 Det / YOLOv8 variants)
  - Real-time playback with tracking overlay
  - Play / Pause / Step / Speed control
  - Export tracked video
"""

import os
import sys
from pathlib import Path

import cv2
import numpy as np

PROJECT_ROOT = str(Path(__file__).resolve().parent.parent)
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

from PySide6.QtWidgets import (
    QApplication, QMainWindow, QWidget, QVBoxLayout, QHBoxLayout,
    QPushButton, QComboBox, QLabel, QSlider, QFileDialog, QGroupBox,
    QStatusBar, QSpinBox, QCheckBox, QSplitter, QProgressBar,
)
from PySide6.QtCore import Qt, QTimer, Signal
from PySide6.QtGui import QImage, QPixmap, QFont

from src.detector.base import build_detector
from src.tracker.sort import SORTTracker
from src.tracker.deepsort import DeepSORTTracker
from src.tracker.bytetrack import ByteTracker
from src.reid.feature_extractor import ReIDExtractor
from src.utils.io import load_sequences, get_image_path
from src.utils.visualization import Visualizer, get_color


class TrackingWorker:
    """Manages tracking state for the GUI."""

    def __init__(self):
        self.tracker = None
        self.detector = None
        self.reid = None
        self.seq_info = None
        self.visualizer = None
        self.current_frame = 0
        self.tracks_cache = {}

    def setup(self, tracker_name, detector_name, seq_info, use_reid=True):
        """Initialize tracker, detector, and sequence."""
        self.seq_info = seq_info
        self.current_frame = 0
        self.tracks_cache = {}

        # Build detector
        det_config = {"name": detector_name, "confidence_threshold": 0.5, "nms_threshold": 0.4}
        self.detector = build_detector(det_config)
        self.detector.load(seq_info["det_file"])

        # Build tracker
        if tracker_name == "SORT":
            self.tracker = SORTTracker(max_age=30, min_hits=3, iou_threshold=0.3)
        elif tracker_name == "DeepSORT":
            self.tracker = DeepSORTTracker(max_age=30, n_init=3, max_cosine_distance=0.2)
            if use_reid:
                self.reid = ReIDExtractor(model_name="osnet_x0_25")
        elif tracker_name == "ByteTrack":
            self.tracker = ByteTracker(max_age=30, min_hits=3, high_threshold=0.6)

        self.visualizer = Visualizer(
            im_width=seq_info["im_width"],
            im_height=seq_info["im_height"],
        )

    def process_frame(self, frame_id):
        """Process a single frame and return annotated image."""
        if self.seq_info is None or self.tracker is None:
            return None, np.empty((0, 5))

        img_path = get_image_path(
            self.seq_info["img_dir"], frame_id, self.seq_info.get("im_ext", ".jpg")
        )
        if not os.path.isfile(img_path):
            return None, np.empty((0, 5))

        image = cv2.imread(img_path)
        detections = self.detector.detect(frame_id, image)

        features = None
        if (
            self.reid is not None
            and isinstance(self.tracker, DeepSORTTracker)
            and len(detections) > 0
        ):
            bboxes = np.array([d.tlbr for d in detections])
            features = self.reid.extract(image, bboxes)

        if isinstance(self.tracker, DeepSORTTracker):
            tracks = self.tracker.update(detections, features=features)
        else:
            tracks = self.tracker.update(detections)

        annotated = self.visualizer.draw_frame(image, tracks, frame_id, detections)
        return annotated, tracks

    def reset(self):
        if self.tracker:
            self.tracker.reset()
        self.current_frame = 0
        self.tracks_cache = {}


class MainWindow(QMainWindow):
    """Main GUI window for MOT visualization."""

    def __init__(self):
        super().__init__()
        self.setWindowTitle("Multi-Object Tracking System")
        self.setMinimumSize(1280, 800)

        self.worker = TrackingWorker()
        self.sequences = []
        self.playing = False
        self.current_frame = 1
        self.timer = QTimer()
        self.timer.timeout.connect(self._on_timer)

        self._setup_ui()
        self._load_sequences()

    def _setup_ui(self):
        central = QWidget()
        self.setCentralWidget(central)
        main_layout = QHBoxLayout(central)

        # Left panel: controls
        left_panel = QVBoxLayout()
        left_panel.setMaximumWidth(320)

        # Dataset group
        dataset_group = QGroupBox("数据集")
        dataset_layout = QVBoxLayout(dataset_group)
        self.data_root_label = QLabel("data/MOT17")
        self.btn_browse = QPushButton("浏览...")
        self.btn_browse.clicked.connect(self._browse_data)
        self.combo_sequence = QComboBox()
        self.combo_sequence.currentIndexChanged.connect(self._on_sequence_changed)
        dataset_layout.addWidget(QLabel("数据路径:"))
        dataset_layout.addWidget(self.data_root_label)
        dataset_layout.addWidget(self.btn_browse)
        dataset_layout.addWidget(QLabel("序列:"))
        dataset_layout.addWidget(self.combo_sequence)
        left_panel.addWidget(dataset_group)

        # Tracker group
        tracker_group = QGroupBox("跟踪器设置")
        tracker_layout = QVBoxLayout(tracker_group)
        self.combo_tracker = QComboBox()
        self.combo_tracker.addItems(["SORT", "DeepSORT", "ByteTrack"])
        self.combo_tracker.setCurrentIndex(1)
        self.combo_detector = QComboBox()
        self.combo_detector.addItems(["mot17_det", "yolov8n", "yolov8s", "yolov8m"])
        self.check_reid = QCheckBox("启用 Re-ID 特征")
        self.check_reid.setChecked(True)
        tracker_layout.addWidget(QLabel("跟踪算法:"))
        tracker_layout.addWidget(self.combo_tracker)
        tracker_layout.addWidget(QLabel("检测器:"))
        tracker_layout.addWidget(self.combo_detector)
        tracker_layout.addWidget(self.check_reid)
        left_panel.addWidget(tracker_group)

        # Control group
        control_group = QGroupBox("播放控制")
        control_layout = QVBoxLayout(control_group)

        btn_row = QHBoxLayout()
        self.btn_start = QPushButton("▶ 开始跟踪")
        self.btn_start.clicked.connect(self._start_tracking)
        self.btn_play = QPushButton("⏸ 暂停")
        self.btn_play.clicked.connect(self._toggle_play)
        self.btn_play.setEnabled(False)
        self.btn_step = QPushButton("⏭ 单步")
        self.btn_step.clicked.connect(self._step_frame)
        self.btn_step.setEnabled(False)
        self.btn_reset = QPushButton("⟲ 重置")
        self.btn_reset.clicked.connect(self._reset)
        btn_row.addWidget(self.btn_start)
        btn_row.addWidget(self.btn_play)
        btn_row.addWidget(self.btn_step)
        btn_row.addWidget(self.btn_reset)
        control_layout.addLayout(btn_row)

        speed_row = QHBoxLayout()
        speed_row.addWidget(QLabel("速度:"))
        self.speed_spin = QSpinBox()
        self.speed_spin.setRange(1, 100)
        self.speed_spin.setValue(25)
        self.speed_spin.setSuffix(" FPS")
        self.speed_spin.valueChanged.connect(self._update_speed)
        speed_row.addWidget(self.speed_spin)
        control_layout.addLayout(speed_row)

        self.slider = QSlider(Qt.Horizontal)
        self.slider.setMinimum(1)
        self.slider.setMaximum(100)
        self.slider.valueChanged.connect(self._on_slider)
        control_layout.addWidget(self.slider)
        self.frame_label = QLabel("帧: 1 / -")
        control_layout.addWidget(self.frame_label)
        left_panel.addWidget(control_group)

        # Export
        self.btn_export = QPushButton("📁 导出视频")
        self.btn_export.clicked.connect(self._export_video)
        self.btn_export.setEnabled(False)
        left_panel.addWidget(self.btn_export)

        # Progress bar
        self.progress = QProgressBar()
        self.progress.setVisible(False)
        left_panel.addWidget(self.progress)

        left_panel.addStretch()

        # Right panel: image display
        self.image_label = QLabel()
        self.image_label.setAlignment(Qt.AlignCenter)
        self.image_label.setMinimumSize(800, 600)
        self.image_label.setStyleSheet("background-color: #2d2d2d; border: 1px solid #555;")

        # Info panel
        self.info_label = QLabel("就绪")
        self.info_label.setFont(QFont("Courier", 10))

        right_layout = QVBoxLayout()
        right_layout.addWidget(self.image_label, stretch=1)
        right_layout.addWidget(self.info_label)

        left_widget = QWidget()
        left_widget.setLayout(left_panel)
        left_widget.setFixedWidth(320)

        right_widget = QWidget()
        right_widget.setLayout(right_layout)

        main_layout.addWidget(left_widget)
        main_layout.addWidget(right_widget, stretch=1)

        # Status bar
        self.statusBar().showMessage("就绪 — 请选择数据集和跟踪器")

    def _load_sequences(self, data_root="data/MOT17"):
        """Load available sequences."""
        self.combo_sequence.clear()
        try:
            self.sequences = load_sequences(data_root, split="train")
            self.sequences += load_sequences(data_root, split="test")
        except FileNotFoundError:
            self.sequences = []

        for seq in self.sequences:
            self.combo_sequence.addItem(seq["name"])

    def _browse_data(self):
        dir_path = QFileDialog.getExistingDirectory(self, "选择 MOT17 数据目录")
        if dir_path:
            self.data_root_label.setText(dir_path)
            self._load_sequences(dir_path)

    def _on_sequence_changed(self, index):
        if 0 <= index < len(self.sequences):
            seq = self.sequences[index]
            self.slider.setMaximum(seq["seq_length"])
            self.frame_label.setText(f"帧: 1 / {seq['seq_length']}")
            self.statusBar().showMessage(
                f"序列: {seq['name']} | {seq['seq_length']}帧 | {seq['im_width']}x{seq['im_height']} @ {seq['frame_rate']}fps"
            )

    def _start_tracking(self):
        idx = self.combo_sequence.currentIndex()
        if idx < 0 or idx >= len(self.sequences):
            self.statusBar().showMessage("请先选择一个序列")
            return

        seq = self.sequences[idx]
        tracker_name = self.combo_tracker.currentText()
        detector_name = self.combo_detector.currentText()

        self.statusBar().showMessage(f"初始化 {tracker_name} + {detector_name}...")
        QApplication.processEvents()

        try:
            self.worker.setup(tracker_name, detector_name, seq, self.check_reid.isChecked())
        except Exception as e:
            self.statusBar().showMessage(f"初始化失败: {e}")
            return

        self.current_frame = 1
        self.worker.reset()
        self.playing = True
        self.btn_play.setEnabled(True)
        self.btn_step.setEnabled(True)
        self.btn_export.setEnabled(True)
        self.btn_play.setText("⏸ 暂停")
        self._update_speed()
        self.timer.start()
        self.statusBar().showMessage(f"跟踪中: {tracker_name} on {seq['name']}")

    def _toggle_play(self):
        self.playing = not self.playing
        if self.playing:
            self.btn_play.setText("⏸ 暂停")
            self.timer.start()
        else:
            self.btn_play.setText("▶ 播放")
            self.timer.stop()

    def _step_frame(self):
        self.playing = False
        self.timer.stop()
        self.btn_play.setText("▶ 播放")
        self._process_next_frame()

    def _reset(self):
        self.timer.stop()
        self.playing = False
        self.current_frame = 1
        self.worker.reset()
        self.btn_play.setText("▶ 播放")
        self.slider.setValue(1)
        self.image_label.clear()
        self.info_label.setText("已重置")
        self.statusBar().showMessage("已重置")

    def _update_speed(self):
        fps = self.speed_spin.value()
        self.timer.setInterval(int(1000 / fps))

    def _on_slider(self, value):
        if not self.playing:
            self.current_frame = value
            self.frame_label.setText(
                f"帧: {value} / {self.slider.maximum()}"
            )

    def _on_timer(self):
        self._process_next_frame()

    def _process_next_frame(self):
        if self.worker.seq_info is None:
            return

        seq_len = self.worker.seq_info["seq_length"]
        if self.current_frame > seq_len:
            self.timer.stop()
            self.playing = False
            self.btn_play.setText("▶ 播放")
            self.statusBar().showMessage("跟踪完成")
            return

        annotated, tracks = self.worker.process_frame(self.current_frame)

        if annotated is not None:
            self._display_image(annotated)
            n_tracks = len(tracks) if len(tracks) > 0 else 0
            self.info_label.setText(
                f"帧: {self.current_frame}/{seq_len} | 跟踪目标: {n_tracks}"
            )

        self.slider.blockSignals(True)
        self.slider.setValue(self.current_frame)
        self.slider.blockSignals(False)
        self.frame_label.setText(f"帧: {self.current_frame} / {seq_len}")
        self.current_frame += 1

    def _display_image(self, image):
        """Convert OpenCV image to QPixmap and display."""
        h, w, c = image.shape
        bytes_per_line = c * w
        rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
        qimg = QImage(rgb.data, w, h, bytes_per_line, QImage.Format_RGB888)
        pixmap = QPixmap.fromImage(qimg)

        # Scale to fit label
        label_size = self.image_label.size()
        scaled = pixmap.scaled(label_size, Qt.KeepAspectRatio, Qt.SmoothTransformation)
        self.image_label.setPixmap(scaled)

    def _export_video(self):
        if self.worker.seq_info is None:
            return

        path, _ = QFileDialog.getSaveFileName(
            self, "保存视频", "output.mp4", "Video (*.mp4)"
        )
        if not path:
            return

        seq = self.worker.seq_info
        self.progress.setVisible(True)
        self.progress.setMaximum(seq["seq_length"])
        self.statusBar().showMessage("正在导出视频...")

        # Reset tracker for full run
        self.worker.reset()
        vis = Visualizer(
            im_width=seq["im_width"],
            im_height=seq["im_height"],
            save_video=True,
            output_path=path,
            fps=seq["frame_rate"],
        )
        vis.start()

        for frame_id in range(1, seq["seq_length"] + 1):
            annotated, tracks = self.worker.process_frame(frame_id)
            if annotated is not None:
                vis.writer.write(annotated)
            self.progress.setValue(frame_id)
            QApplication.processEvents()

        vis.finish()
        self.progress.setVisible(False)
        self.statusBar().showMessage(f"视频已保存至: {path}")


def main():
    app = QApplication(sys.argv)
    app.setStyle("Fusion")

    # Dark theme
    from PySide6.QtGui import QPalette, QColor
    palette = QPalette()
    palette.setColor(QPalette.Window, QColor(53, 53, 53))
    palette.setColor(QPalette.WindowText, Qt.white)
    palette.setColor(QPalette.Base, QColor(35, 35, 35))
    palette.setColor(QPalette.AlternateBase, QColor(53, 53, 53))
    palette.setColor(QPalette.ToolTipBase, QColor(25, 25, 25))
    palette.setColor(QPalette.ToolTipText, Qt.white)
    palette.setColor(QPalette.Text, Qt.white)
    palette.setColor(QPalette.Button, QColor(53, 53, 53))
    palette.setColor(QPalette.ButtonText, Qt.white)
    palette.setColor(QPalette.BrightText, Qt.red)
    palette.setColor(QPalette.Link, QColor(42, 130, 218))
    palette.setColor(QPalette.Highlight, QColor(42, 130, 218))
    palette.setColor(QPalette.HighlightedText, QColor(35, 35, 35))
    app.setPalette(palette)

    window = MainWindow()
    window.show()
    sys.exit(app.exec())


if __name__ == "__main__":
    main()

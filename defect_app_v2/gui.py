from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
from PySide6.QtCore import Qt
from PySide6.QtGui import QColor, QFont, QImage, QPixmap
from PySide6.QtWidgets import QApplication, QFileDialog, QFrame, QHBoxLayout, QLabel, QMainWindow, QMessageBox, QPushButton, QPlainTextEdit, QStatusBar, QVBoxLayout, QWidget

from .inference import DefectPipelineV2


def to_pixmap(image: np.ndarray) -> QPixmap:
    qimage = QImage(image.data, image.shape[1], image.shape[0], image.strides[0], QImage.Format.Format_RGB888)
    return QPixmap.fromImage(qimage.copy())


class MainWindow(QMainWindow):
    def __init__(self) -> None:
        super().__init__()
        self.pipeline = DefectPipelineV2()
        self.current_path: Path | None = None
        self.setWindowTitle("WeldVision V2")
        self.resize(1420, 900)
        self._build_ui()
        self._apply_theme()

    def _build_ui(self) -> None:
        root = QWidget()
        layout = QHBoxLayout(root)
        layout.setContentsMargins(18, 18, 18, 18)
        layout.setSpacing(18)

        left = QFrame()
        left.setObjectName("Panel")
        left_layout = QVBoxLayout(left)
        title = QLabel("WeldVision V2")
        title.setObjectName("Title")
        subtitle = QLabel("Бинарная сегментация дефекта -> ROI -> классификация типа дефекта.")
        subtitle.setWordWrap(True)
        open_button = QPushButton("Открыть изображение")
        open_button.clicked.connect(self.open_image)
        rerun_button = QPushButton("Повторить анализ")
        rerun_button.clicked.connect(self.run_inference)
        self.result_box = QPlainTextEdit()
        self.result_box.setReadOnly(True)
        left_layout.addWidget(title)
        left_layout.addWidget(subtitle)
        left_layout.addWidget(open_button)
        left_layout.addWidget(rerun_button)
        left_layout.addWidget(self.result_box, 1)

        right = QFrame()
        right.setObjectName("Panel")
        right_layout = QVBoxLayout(right)
        self.original = QLabel("Оригинал")
        self.overlay = QLabel("Overlay")
        for widget in (self.original, self.overlay):
            widget.setAlignment(Qt.AlignmentFlag.AlignCenter)
            widget.setMinimumSize(420, 320)
            widget.setStyleSheet("border: 1px dashed rgba(255,255,255,0.14); border-radius: 18px;")
            right_layout.addWidget(widget, 1)

        layout.addWidget(left, 0)
        layout.addWidget(right, 1)
        self.setCentralWidget(root)
        self.setStatusBar(QStatusBar())
        self.statusBar().showMessage("V2 pipeline ready")

    def _apply_theme(self) -> None:
        app = QApplication.instance()
        if app:
            app.setFont(QFont("Segoe UI", 10))
            palette = app.palette()
            palette.setColor(palette.ColorRole.Window, QColor("#08111d"))
            app.setPalette(palette)
        self.setStyleSheet(
            """
            QMainWindow { background: qlineargradient(x1:0,y1:0,x2:1,y2:1, stop:0 #07111d, stop:1 #143042); }
            #Panel { background-color: rgba(8, 16, 28, 0.82); border: 1px solid rgba(255,255,255,0.08); border-radius: 24px; }
            #Title { font-size: 28px; font-weight: 700; color: #f8fafc; }
            QLabel, QPlainTextEdit { color: #eef2ff; }
            QPushButton { background-color: #0f766e; color: white; border: none; border-radius: 14px; padding: 10px 16px; font-weight: 700; }
            QPlainTextEdit { background-color: rgba(2, 6, 12, 0.68); border-radius: 18px; padding: 10px; }
            """
        )

    def open_image(self) -> None:
        file_path, _ = QFileDialog.getOpenFileName(self, "Выберите изображение", ".", "Images (*.png *.jpg *.jpeg *.bmp)")
        if file_path:
            self.current_path = Path(file_path)
            self.run_inference()

    def run_inference(self) -> None:
        if not self.current_path:
            QMessageBox.information(self, "Нет файла", "Сначала выберите изображение.")
            return
        result = self.pipeline.predict(self.current_path)
        self.original.setPixmap(to_pixmap(result.image).scaled(self.original.size(), Qt.AspectRatioMode.KeepAspectRatio, Qt.TransformationMode.SmoothTransformation))
        self.overlay.setPixmap(to_pixmap(result.overlay).scaled(self.overlay.size(), Qt.AspectRatioMode.KeepAspectRatio, Qt.TransformationMode.SmoothTransformation))
        if result.detections:
            lines = []
            for idx, det in enumerate(result.detections, start=1):
                lines.append(f"{idx}. Тип: {det.label_name}\n   Confidence: {det.confidence:.3f}\n   BBox: {det.bbox}\n   Площадь: {det.area}px")
            self.result_box.setPlainText("\n\n".join(lines))
        else:
            self.result_box.setPlainText("Дефекты не обнаружены.")
        self.statusBar().showMessage(f"V2 analyzed: {self.current_path.name}")


def run() -> None:
    app = QApplication(sys.argv)
    window = MainWindow()
    window.show()
    sys.exit(app.exec())

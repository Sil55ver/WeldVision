from __future__ import annotations

import sys
import ctypes
from pathlib import Path

import cv2
import numpy as np
from PySide6.QtCore import QTimer, Qt
from PySide6.QtGui import QColor, QFont, QIcon, QImage, QPixmap
from PySide6.QtWidgets import (
    QApplication,
    QDialog,
    QFileDialog,
    QFrame,
    QHBoxLayout,
    QLabel,
    QMainWindow,
    QMessageBox,
    QPushButton,
    QPlainTextEdit,
    QStatusBar,
    QVBoxLayout,
    QWidget,
)

from .inference import DefectPipelineV31


def to_pixmap(image: np.ndarray) -> QPixmap:
    qimage = QImage(image.data, image.shape[1], image.shape[0], image.strides[0], QImage.Format.Format_RGB888)
    return QPixmap.fromImage(qimage.copy())


def resolve_asset_path(name: str) -> Path:
    if getattr(sys, "frozen", False):
        root = Path(getattr(sys, "_MEIPASS", Path(sys.executable).resolve().parent))
    else:
        root = Path(__file__).resolve().parent.parent
    return root / "assets" / name


class CameraDialog(QDialog):
    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.setWindowTitle("Снимок с камеры")
        icon_path = resolve_asset_path("weld_vision_icon_final.ico")
        if icon_path.exists():
            self.setWindowIcon(QIcon(str(icon_path)))
        self.resize(960, 720)
        self.capture = cv2.VideoCapture(0)
        self.timer = QTimer(self)
        self.timer.timeout.connect(self._update_frame)
        self.latest_frame: np.ndarray | None = None
        self.captured_frame: np.ndarray | None = None
        self._build_ui()
        if not self.capture.isOpened():
            raise RuntimeError("Не удалось открыть камеру.")
        self.timer.start(30)

    def _build_ui(self) -> None:
        layout = QVBoxLayout(self)
        layout.setContentsMargins(16, 16, 16, 16)
        layout.setSpacing(12)

        self.preview = QLabel("Идет подключение к камере...")
        self.preview.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.preview.setMinimumSize(800, 560)
        self.preview.setStyleSheet(
            "border: 1px dashed rgba(255,255,255,0.14); border-radius: 18px; background-color: rgba(2, 6, 12, 0.35);"
        )

        buttons = QHBoxLayout()
        capture_button = QPushButton("Сделать снимок")
        capture_button.clicked.connect(self._capture_frame)
        cancel_button = QPushButton("Закрыть")
        cancel_button.clicked.connect(self.reject)
        buttons.addWidget(capture_button)
        buttons.addWidget(cancel_button)

        layout.addWidget(self.preview, 1)
        layout.addLayout(buttons)

    def _update_frame(self) -> None:
        ok, frame = self.capture.read()
        if not ok:
            return
        frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        self.latest_frame = frame_rgb
        self.preview.setPixmap(
            to_pixmap(frame_rgb).scaled(
                self.preview.size(),
                Qt.AspectRatioMode.KeepAspectRatio,
                Qt.TransformationMode.SmoothTransformation,
            )
        )

    def _capture_frame(self) -> None:
        if self.latest_frame is None:
            QMessageBox.information(self, "Нет кадра", "Камера еще не успела передать кадр.")
            return
        self.captured_frame = self.latest_frame.copy()
        self.accept()

    def closeEvent(self, event) -> None:  # type: ignore[override]
        self.timer.stop()
        if self.capture.isOpened():
            self.capture.release()
        super().closeEvent(event)


class MainWindow(QMainWindow):
    def __init__(self) -> None:
        super().__init__()
        self.pipeline = DefectPipelineV31()
        self.current_path: Path | None = None
        self.setWindowTitle("Weld Vision V 1.0")
        icon_path = resolve_asset_path("weld_vision_icon_final.ico")
        if icon_path.exists():
            self.setWindowIcon(QIcon(str(icon_path)))
        self.resize(1460, 920)
        self._build_ui()
        self._apply_theme()

    def _build_ui(self) -> None:
        root = QWidget()
        layout = QHBoxLayout(root)
        layout.setContentsMargins(18, 18, 18, 18)
        layout.setSpacing(18)

        left_panel = QFrame()
        left_panel.setObjectName("Panel")
        left_layout = QVBoxLayout(left_panel)
        left_layout.setSpacing(16)

        title = QLabel("Weld Vision V 1.0")
        title.setObjectName("Title")

        subtitle = QLabel(
            "Приложение для выделения области контроля сварного шва и определения вероятного типа дефекта."
        )
        subtitle.setObjectName("Subtitle")
        subtitle.setWordWrap(True)

        note = QLabel(
            "Важно: маска показывает область контроля шва и подозрительные зоны, а не обязательно точный контур дефекта."
        )
        note.setObjectName("InfoText")
        note.setWordWrap(True)

        open_button = QPushButton("Открыть изображение")
        open_button.clicked.connect(self.open_image)
        camera_button = QPushButton("Сделать снимок")
        camera_button.clicked.connect(self.open_camera)

        self.path_label = QLabel("Файл не выбран")
        self.path_label.setObjectName("PathLabel")
        self.path_label.setWordWrap(True)

        result_title = QLabel("Результат анализа")
        result_title.setObjectName("SectionTitle")

        self.result_box = QPlainTextEdit()
        self.result_box.setReadOnly(True)
        self.result_box.setPlaceholderText(
            "Здесь появятся вероятные типы дефектов и уровень уверенности модели."
        )

        left_layout.addWidget(title)
        left_layout.addWidget(subtitle)
        left_layout.addWidget(note)
        left_layout.addWidget(open_button)
        left_layout.addWidget(camera_button)
        left_layout.addWidget(self.path_label)
        left_layout.addWidget(result_title)
        left_layout.addWidget(self.result_box, 1)

        right_panel = QFrame()
        right_panel.setObjectName("Panel")
        right_layout = QVBoxLayout(right_panel)
        right_layout.setSpacing(14)

        original_title = QLabel("Исходное изображение")
        original_title.setObjectName("SectionTitle")
        self.original = QLabel("Изображение еще не загружено")
        self.original.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.original.setMinimumSize(420, 320)
        self.original.setObjectName("ImageBox")

        overlay_title = QLabel("Область контроля и найденные зоны")
        overlay_title.setObjectName("SectionTitle")
        self.overlay = QLabel("После анализа здесь появится результат выделения области шва")
        self.overlay.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.overlay.setMinimumSize(420, 320)
        self.overlay.setObjectName("ImageBox")

        right_layout.addWidget(original_title)
        right_layout.addWidget(self.original, 1)
        right_layout.addWidget(overlay_title)
        right_layout.addWidget(self.overlay, 1)

        layout.addWidget(left_panel, 0)
        layout.addWidget(right_panel, 1)

        self.setCentralWidget(root)
        self.setStatusBar(QStatusBar())
        self.statusBar().showMessage("Приложение готово к работе")

    def _apply_theme(self) -> None:
        app = QApplication.instance()
        if app:
            app.setFont(QFont("Segoe UI", 10))
            palette = app.palette()
            palette.setColor(palette.ColorRole.Window, QColor("#0b1422"))
            app.setPalette(palette)

        self.setStyleSheet(
            """
            QMainWindow {
                background: qlineargradient(x1:0,y1:0,x2:1,y2:1, stop:0 #08111d, stop:1 #16354a);
            }
            #Panel {
                background-color: rgba(8, 16, 28, 0.84);
                border: 1px solid rgba(255,255,255,0.08);
                border-radius: 24px;
            }
            #Title {
                font-size: 30px;
                font-weight: 700;
                color: #f8fafc;
            }
            #Subtitle {
                color: #dbeafe;
                font-size: 15px;
            }
            #InfoText, #PathLabel {
                color: #cbd5e1;
                font-size: 13px;
            }
            #SectionTitle {
                color: #e2e8f0;
                font-size: 17px;
                font-weight: 600;
            }
            #ImageBox {
                color: #cbd5e1;
                border: 1px dashed rgba(255,255,255,0.14);
                border-radius: 18px;
                background-color: rgba(2, 6, 12, 0.35);
            }
            QLabel, QPlainTextEdit {
                color: #eef2ff;
            }
            QPushButton {
                background-color: #0f766e;
                color: white;
                border: none;
                border-radius: 14px;
                padding: 11px 16px;
                font-weight: 700;
            }
            QPushButton:hover {
                background-color: #0d9488;
            }
            QPlainTextEdit {
                background-color: rgba(2, 6, 12, 0.72);
                border-radius: 18px;
                border: 1px solid rgba(255,255,255,0.10);
                padding: 14px;
                font-size: 16px;
            }
            """
        )

    def open_image(self) -> None:
        file_path, _ = QFileDialog.getOpenFileName(
            self,
            "Выберите изображение",
            ".",
            "Images (*.png *.jpg *.jpeg *.bmp)",
        )
        if file_path:
            self.current_path = Path(file_path)
            self.path_label.setText(f"Текущий файл: {self.current_path}")
            self.run_inference()

    def open_camera(self) -> None:
        try:
            dialog = CameraDialog(self)
        except RuntimeError as error:
            QMessageBox.warning(self, "Камера недоступна", str(error))
            return
        if dialog.exec() == QDialog.DialogCode.Accepted and dialog.captured_frame is not None:
            self.current_path = None
            self.path_label.setText("Источник: снимок с камеры")
            self.run_inference(image_array=dialog.captured_frame)

    def run_inference(self, image_array: np.ndarray | None = None) -> None:
        if image_array is None and not self.current_path:
            QMessageBox.information(self, "Нет файла", "Сначала выберите изображение.")
            return

        if image_array is not None:
            result = self.pipeline.predict_array(image_array)
        else:
            result = self.pipeline.predict(self.current_path)

        self.original.setPixmap(
            to_pixmap(result.image).scaled(
                self.original.size(),
                Qt.AspectRatioMode.KeepAspectRatio,
                Qt.TransformationMode.SmoothTransformation,
            )
        )
        self.overlay.setPixmap(
            to_pixmap(result.overlay).scaled(
                self.overlay.size(),
                Qt.AspectRatioMode.KeepAspectRatio,
                Qt.TransformationMode.SmoothTransformation,
            )
        )

        if result.detections:
            lines = []
            for idx, det in enumerate(result.detections, start=1):
                lines.append(
                    f"{idx}. Вероятный тип: {det.label_name}\n"
                    f"   Уверенность: {det.confidence:.3f}"
                )
            self.result_box.setPlainText("\n\n".join(lines))
        else:
            self.result_box.setPlainText("Подозрительные зоны не обнаружены.")

        source_name = self.current_path.name if self.current_path else "снимок с камеры"
        self.statusBar().showMessage(f"Готово: {source_name}")


def run() -> None:
    if sys.platform.startswith("win"):
        try:
            ctypes.windll.shell32.SetCurrentProcessExplicitAppUserModelID("WeldVision.V1.0")
        except Exception:
            pass
    app = QApplication(sys.argv)
    icon_path = resolve_asset_path("weld_vision_icon_final.ico")
    if icon_path.exists():
        app.setWindowIcon(QIcon(str(icon_path)))
    window = MainWindow()
    window.show()
    sys.exit(app.exec())

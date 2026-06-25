from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
from PySide6.QtCore import Qt
from PySide6.QtGui import QAction, QColor, QFont, QImage, QPixmap
from PySide6.QtWidgets import (
    QApplication,
    QFileDialog,
    QFrame,
    QGridLayout,
    QHBoxLayout,
    QLabel,
    QMainWindow,
    QMessageBox,
    QPushButton,
    QPlainTextEdit,
    QSizePolicy,
    QStatusBar,
    QVBoxLayout,
    QWidget,
)

from .inference import DefectPredictor
from .settings import load_app_config

MASK_COLORS = np.array(
    [
        [12, 18, 28],
        [239, 83, 80],
        [38, 166, 154],
        [255, 202, 40],
        [66, 165, 245],
        [171, 71, 188],
    ],
    dtype=np.uint8,
)


def to_pixmap(image: np.ndarray) -> QPixmap:
    if image.ndim == 2:
        qimage = QImage(image.data, image.shape[1], image.shape[0], image.strides[0], QImage.Format.Format_Grayscale8)
    else:
        qimage = QImage(image.data, image.shape[1], image.shape[0], image.strides[0], QImage.Format.Format_RGB888)
    return QPixmap.fromImage(qimage.copy())


def colorize_mask(mask: np.ndarray) -> np.ndarray:
    palette = MASK_COLORS
    if mask.max() >= len(palette):
        extra = np.tile(np.array([[245, 245, 245]], dtype=np.uint8), (int(mask.max()) - len(palette) + 1, 1))
        palette = np.vstack([palette, extra])
    return palette[mask]


class ImageCard(QFrame):
    def __init__(self, title: str, subtitle: str):
        super().__init__()
        self.setObjectName("ImageCard")
        layout = QVBoxLayout(self)
        layout.setContentsMargins(16, 16, 16, 16)
        layout.setSpacing(10)

        title_label = QLabel(title)
        title_label.setObjectName("CardTitle")
        subtitle_label = QLabel(subtitle)
        subtitle_label.setObjectName("CardSubtitle")
        subtitle_label.setWordWrap(True)

        self.image_label = QLabel("Предпросмотр появится после анализа")
        self.image_label.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.image_label.setMinimumSize(320, 240)
        self.image_label.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Expanding)
        self.image_label.setObjectName("ImageViewport")

        layout.addWidget(title_label)
        layout.addWidget(subtitle_label)
        layout.addWidget(self.image_label, 1)

    def set_image(self, image: np.ndarray) -> None:
        pixmap = to_pixmap(image)
        self.image_label.setPixmap(
            pixmap.scaled(
                self.image_label.size(),
                Qt.AspectRatioMode.KeepAspectRatio,
                Qt.TransformationMode.SmoothTransformation,
            )
        )

    def resizeEvent(self, event) -> None:
        super().resizeEvent(event)
        pixmap = self.image_label.pixmap()
        if pixmap:
            self.image_label.setPixmap(
                pixmap.scaled(
                    self.image_label.size(),
                    Qt.AspectRatioMode.KeepAspectRatio,
                    Qt.TransformationMode.SmoothTransformation,
                )
            )


class StatCard(QFrame):
    def __init__(self, title: str, value: str):
        super().__init__()
        self.setObjectName("StatCard")
        layout = QVBoxLayout(self)
        layout.setContentsMargins(14, 12, 14, 12)
        layout.setSpacing(4)

        title_label = QLabel(title)
        title_label.setObjectName("StatTitle")
        self.value_label = QLabel(value)
        self.value_label.setObjectName("StatValue")

        layout.addWidget(title_label)
        layout.addWidget(self.value_label)

    def set_value(self, value: str) -> None:
        self.value_label.setText(value)


class MainWindow(QMainWindow):
    def __init__(self) -> None:
        super().__init__()
        self.config = load_app_config()
        self.predictor = DefectPredictor(self.config)
        self.current_path: Path | None = None
        self.setWindowTitle("WeldVision SegFormer")
        self.resize(1560, 940)
        self._build_ui()
        self._apply_theme()

    def _build_ui(self) -> None:
        root = QWidget()
        main_layout = QHBoxLayout(root)
        main_layout.setContentsMargins(18, 18, 18, 18)
        main_layout.setSpacing(18)

        sidebar = QFrame()
        sidebar.setObjectName("Sidebar")
        sidebar_layout = QVBoxLayout(sidebar)
        sidebar_layout.setContentsMargins(22, 22, 22, 22)
        sidebar_layout.setSpacing(16)

        hero = QFrame()
        hero.setObjectName("HeroPanel")
        hero_layout = QVBoxLayout(hero)
        hero_layout.setContentsMargins(18, 18, 18, 18)
        hero_layout.setSpacing(8)

        badge = QLabel("SegFormer Desktop")
        badge.setObjectName("HeroBadge")
        title = QLabel("WeldVision")
        title.setObjectName("HeroTitle")
        subtitle = QLabel(
            "Сегментация дефектов сварного шва, определение типа повреждения и его локализации на изображении."
        )
        subtitle.setObjectName("HeroSubtitle")
        subtitle.setWordWrap(True)
        hero_layout.addWidget(badge)
        hero_layout.addWidget(title)
        hero_layout.addWidget(subtitle)

        button_row = QHBoxLayout()
        button_row.setSpacing(10)
        open_button = QPushButton("Открыть изображение")
        open_button.clicked.connect(self.open_image)
        predict_button = QPushButton("Повторить анализ")
        predict_button.setObjectName("SecondaryButton")
        predict_button.clicked.connect(self.run_inference)
        button_row.addWidget(open_button)
        button_row.addWidget(predict_button)

        stats_layout = QGridLayout()
        stats_layout.setHorizontalSpacing(10)
        stats_layout.setVerticalSpacing(10)
        self.device_card = StatCard("Устройство", str(self.predictor.device).upper())
        self.model_card = StatCard(
            "Чекпоинт",
            self.config.checkpoint_path.name if self.config.checkpoint_path.exists() else "Не найден",
        )
        self.defect_count_card = StatCard("Найдено областей", "0")
        self.image_card = StatCard("Файл", "Не выбран")
        stats_layout.addWidget(self.device_card, 0, 0)
        stats_layout.addWidget(self.model_card, 0, 1)
        stats_layout.addWidget(self.defect_count_card, 1, 0)
        stats_layout.addWidget(self.image_card, 1, 1)

        result_label = QLabel("Результаты анализа")
        result_label.setObjectName("PanelTitle")
        self.result_text = QPlainTextEdit()
        self.result_text.setReadOnly(True)
        self.result_text.setPlaceholderText("После анализа здесь появятся типы дефектов, координаты, площадь и уверенность модели.")

        tip = QLabel(
            "Подсказка: для лучшего качества используйте изображения с чёткой областью шва и обученный чекпоинт из `checkpoints/segformer_defects.pt`."
        )
        tip.setObjectName("TipText")
        tip.setWordWrap(True)

        sidebar_layout.addWidget(hero)
        sidebar_layout.addLayout(button_row)
        sidebar_layout.addLayout(stats_layout)
        sidebar_layout.addWidget(result_label)
        sidebar_layout.addWidget(self.result_text, 1)
        sidebar_layout.addWidget(tip)

        content = QWidget()
        content_layout = QVBoxLayout(content)
        content_layout.setContentsMargins(0, 0, 0, 0)
        content_layout.setSpacing(18)

        top_banner = QFrame()
        top_banner.setObjectName("TopBanner")
        top_banner_layout = QHBoxLayout(top_banner)
        top_banner_layout.setContentsMargins(18, 16, 18, 16)
        top_banner_layout.setSpacing(12)
        banner_title = QLabel("Визуализация сегментации")
        banner_title.setObjectName("BannerTitle")
        banner_text = QLabel("Слева исходное изображение, справа overlay и чистая маска для проверки качества локализации.")
        banner_text.setObjectName("BannerText")
        banner_text.setWordWrap(True)
        top_banner_layout.addWidget(banner_title)
        top_banner_layout.addWidget(banner_text, 1)

        image_grid = QGridLayout()
        image_grid.setSpacing(18)
        self.original_card = ImageCard("Исходное изображение", "Оригинальный кадр без постобработки.")
        self.overlay_card = ImageCard("Overlay", "Наложение маски SegFormer на исходное изображение.")
        self.mask_card = ImageCard("Цветная маска", "Чистая предсказанная карта классов для оценки границ.")
        image_grid.addWidget(self.original_card, 0, 0)
        image_grid.addWidget(self.overlay_card, 0, 1)
        image_grid.addWidget(self.mask_card, 1, 0, 1, 2)

        content_layout.addWidget(top_banner)
        content_layout.addLayout(image_grid, 1)

        main_layout.addWidget(sidebar, 0)
        main_layout.addWidget(content, 1)
        self.setCentralWidget(root)

        menu = self.menuBar().addMenu("Файл")
        open_action = QAction("Открыть", self)
        open_action.triggered.connect(self.open_image)
        menu.addAction(open_action)

        self.setStatusBar(QStatusBar())
        self.statusBar().showMessage("Приложение готово к анализу")

    def _apply_theme(self) -> None:
        app = QApplication.instance()
        if app:
            app.setFont(QFont("Segoe UI", 10))
            palette = app.palette()
            palette.setColor(palette.ColorRole.Window, QColor("#08111d"))
            palette.setColor(palette.ColorRole.WindowText, QColor("#f8fafc"))
            app.setPalette(palette)

        self.setStyleSheet(
            """
            QMainWindow {
                background: qlineargradient(x1:0, y1:0, x2:1, y2:1,
                    stop:0 #06111d, stop:0.45 #0d2033, stop:1 #10374a);
            }
            QMenuBar, QMenu {
                background-color: rgba(4, 10, 18, 0.84);
                color: #edf2f7;
                border: 1px solid rgba(255, 255, 255, 0.06);
            }
            #Sidebar, #ImageCard, #StatCard, #TopBanner {
                background-color: rgba(7, 14, 24, 0.78);
                border: 1px solid rgba(255, 255, 255, 0.08);
                border-radius: 24px;
            }
            #HeroPanel {
                background: qlineargradient(x1:0, y1:0, x2:1, y2:1,
                    stop:0 rgba(249, 115, 22, 0.24),
                    stop:0.55 rgba(29, 78, 216, 0.18),
                    stop:1 rgba(16, 185, 129, 0.14));
                border: 1px solid rgba(255, 255, 255, 0.08);
                border-radius: 24px;
            }
            #HeroBadge {
                color: #fdba74;
                font-size: 12px;
                font-weight: 700;
                text-transform: uppercase;
                letter-spacing: 1px;
            }
            #HeroTitle {
                font-size: 34px;
                font-weight: 700;
                color: #f8fafc;
            }
            #HeroSubtitle, #BannerText, #TipText, #CardSubtitle {
                color: rgba(226, 232, 240, 0.82);
                font-size: 13px;
            }
            #BannerTitle, #PanelTitle, #CardTitle {
                color: #f8fafc;
                font-size: 16px;
                font-weight: 700;
            }
            #StatTitle {
                color: rgba(226, 232, 240, 0.70);
                font-size: 12px;
            }
            #StatValue {
                color: #ffffff;
                font-size: 18px;
                font-weight: 700;
            }
            #ImageViewport {
                border-radius: 18px;
                border: 1px dashed rgba(255, 255, 255, 0.14);
                background: rgba(255, 255, 255, 0.02);
                color: rgba(226, 232, 240, 0.70);
            }
            QPushButton {
                background-color: #f97316;
                color: white;
                border: none;
                border-radius: 16px;
                padding: 12px 18px;
                font-size: 14px;
                font-weight: 700;
            }
            QPushButton:hover {
                background-color: #fb923c;
            }
            QPushButton#SecondaryButton {
                background-color: rgba(255, 255, 255, 0.08);
                border: 1px solid rgba(255, 255, 255, 0.10);
            }
            QPushButton#SecondaryButton:hover {
                background-color: rgba(255, 255, 255, 0.13);
            }
            QPlainTextEdit {
                background-color: rgba(2, 6, 12, 0.68);
                color: #e5eef9;
                border-radius: 18px;
                border: 1px solid rgba(255, 255, 255, 0.06);
                padding: 10px;
            }
            QLabel {
                color: #f1f5f9;
            }
            QStatusBar {
                color: #dbeafe;
            }
            """
        )

    def open_image(self) -> None:
        file_path, _ = QFileDialog.getOpenFileName(
            self,
            "Выберите изображение",
            str(self.config.project_root),
            "Images (*.png *.jpg *.jpeg *.bmp)",
        )
        if file_path:
            self.current_path = Path(file_path)
            self.run_inference()

    def run_inference(self) -> None:
        if not self.current_path:
            QMessageBox.information(self, "Изображение не выбрано", "Сначала выберите файл для анализа.")
            return

        try:
            result = self.predictor.predict(self.current_path)
        except Exception as exc:
            QMessageBox.critical(self, "Ошибка анализа", str(exc))
            return

        self.original_card.set_image(result.image)
        self.overlay_card.set_image(result.overlay)
        self.mask_card.set_image(colorize_mask(result.mask))
        self.result_text.setPlainText(self._format_instances(result.instances))
        self.defect_count_card.set_value(str(len(result.instances)))
        self.image_card.set_value(self.current_path.name)
        self.statusBar().showMessage(f"Последний анализ: {self.current_path.name}")

    def _format_instances(self, instances) -> str:
        if not instances:
            return "Дефекты не обнаружены."

        lines = []
        for index, item in enumerate(instances, start=1):
            x1, y1, x2, y2 = item.bbox
            lines.append(
                f"{index}. Тип: {item.label_name}\n"
                f"   Уверенность: {item.confidence:.3f}\n"
                f"   BBox: ({x1}, {y1}) - ({x2}, {y2})\n"
                f"   Центр: ({item.center[0]}, {item.center[1]})\n"
                f"   Площадь: {item.area} px"
            )
        return "\n\n".join(lines)


def run() -> None:
    app = QApplication(sys.argv)
    window = MainWindow()
    window.show()
    sys.exit(app.exec())

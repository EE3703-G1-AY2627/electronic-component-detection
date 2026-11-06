"""The centre of the window: the photo on the breadboard, with its bounding boxes, class labels and scores."""

from PIL import Image
from PySide6.QtCore import QPoint, QRectF, QSize, Qt, QVariantAnimation, Signal
from PySide6.QtGui import QColor, QFont, QFontMetrics, QImage, QPainter, QPen, QPixmap
from PySide6.QtWidgets import QProgressBar, QWidget

from app.core.results import Detection
from app.ui import theme
from app.ui.widgets.breadboard import channel_rect, paint_breadboard

PHOTO_MARGIN = 24
TAG_HEIGHT = 20
TAG_PADDING = 6
FADE_MS = 180
DIMMED_ALPHA = 0.3
SHADOW_ALPHA = 60


class ImageStage(QWidget):
    hovered = Signal(int)  # Index of the detection under the cursor, or -1

    def __init__(self):
        super().__init__()
        self.setMinimumSize(480, 480)
        self.setMouseTracking(True)
        self.setAccessibleName("Photo with detected components")

        self._photo: QPixmap | None = None
        self._detections: list[Detection] = []
        self._highlighted = -1
        self._board: QPixmap | None = None
        self._scaled_photo: QPixmap | None = None
        self._opacity = 1.0

        self._fade = QVariantAnimation(self, startValue=0.0, endValue=1.0, duration=FADE_MS)
        self._fade.valueChanged.connect(self._set_opacity)

        self._progress = QProgressBar(self, textVisible=False, minimum=0, maximum=0)
        self._progress.hide()

        self._tag_font = QFont(theme.DATA_FONTS)
        self._tag_font.setPixelSize(12)
        self._tag_font.setWeight(QFont.Weight.DemiBold)

    def set_photo(self, photo: Image.Image | None) -> None:
        self._photo = None
        if photo is not None:
            width, height = photo.size
            image = QImage(photo.tobytes(), width, height, 3 * width, QImage.Format.Format_RGB888)
            self._photo = QPixmap.fromImage(image)
        self._scaled_photo = None
        self.set_detections([])

    def set_detections(self, detections: list[Detection], animate: bool = False) -> None:
        self._detections = detections
        self._highlighted = -1
        if animate:
            self._fade.start()
        self.update()

    def set_busy(self, busy: bool) -> None:
        self._progress.setVisible(busy)

    def highlight(self, index: int) -> None:
        if index != self._highlighted:
            self._highlighted = index
            self.update()

    def _set_opacity(self, value: float) -> None:
        self._opacity = value
        self.update()

    def resizeEvent(self, event) -> None:
        self._board = None
        self._scaled_photo = None
        self._progress.setGeometry(0, 0, self.width(), 4)

    def leaveEvent(self, event) -> None:
        self.hovered.emit(-1)
        self.highlight(-1)

    def mouseMoveEvent(self, event) -> None:
        index = self._detection_at(event.position().toPoint())
        if index != self._highlighted:
            self.highlight(index)
            self.hovered.emit(index)

    def paintEvent(self, event) -> None:
        painter = QPainter(self)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing)
        self._draw_board(painter)
        if self._photo is None:
            self._draw_empty_message(painter)
            return
        self._draw_photo(painter)
        self._draw_detections(painter)

    def _draw_board(self, painter: QPainter) -> None:
        if self._board is None:
            self._board = paint_breadboard(self.size(), self.devicePixelRatioF())
        painter.drawPixmap(0, 0, self._board)

    def _draw_empty_message(self, painter: QPainter) -> None:
        groove = channel_rect(self.size())
        title_font = QFont(theme.DISPLAY_FONTS)
        title_font.setPixelSize(max(16, round(groove.height() * 0.3)))
        title_font.setWeight(QFont.Weight.DemiBold)
        caption_font = QFont(theme.DISPLAY_FONTS)
        caption_font.setPixelSize(14)

        painter.setPen(QColor(theme.INK))
        painter.setFont(title_font)
        title_area = QRectF(groove.left(), groove.top(), groove.width(), groove.height() * 0.62)
        painter.drawText(title_area, Qt.AlignmentFlag.AlignHCenter | Qt.AlignmentFlag.AlignBottom, "Upload a photo of your components")
        painter.setFont(caption_font)
        caption_area = QRectF(groove.left(), title_area.bottom() + 4, groove.width(), groove.height() * 0.38 - 4)
        painter.drawText(caption_area, Qt.AlignmentFlag.AlignHCenter | Qt.AlignmentFlag.AlignTop, "LEDs, resistors and capacitors are detected and counted")

    def _photo_rect(self) -> QRectF:
        """Where the photo goes: as large as fits inside the margin, centred."""
        fitted = QSize(self._photo.size()).scaled(self.size() - QSize(2, 2) * PHOTO_MARGIN, Qt.AspectRatioMode.KeepAspectRatio)
        left = (self.width() - fitted.width()) / 2
        top = (self.height() - fitted.height()) / 2
        return QRectF(left, top, fitted.width(), fitted.height())

    def _draw_photo(self, painter: QPainter) -> None:
        rect = self._photo_rect()
        if self._scaled_photo is None:
            ratio = self.devicePixelRatioF()
            self._scaled_photo = self._photo.scaled(
                rect.size().toSize() * ratio, Qt.AspectRatioMode.KeepAspectRatio, Qt.TransformationMode.SmoothTransformation
            )
            self._scaled_photo.setDevicePixelRatio(ratio)
        # A soft shadow and a thin edge lift the photo off the board.
        painter.fillRect(rect.adjusted(-3, 2, 3, 7), QColor(0, 0, 0, SHADOW_ALPHA))
        painter.fillRect(rect.adjusted(-1, -1, 1, 1), QColor(theme.INK))
        painter.drawPixmap(rect.topLeft(), self._scaled_photo)

    def _box_rect(self, detection: Detection, photo_rect: QRectF) -> QRectF:
        scale = photo_rect.width() / self._photo.width()
        x1, y1, x2, y2 = detection.box
        return QRectF(photo_rect.left() + x1 * scale, photo_rect.top() + y1 * scale, (x2 - x1) * scale, (y2 - y1) * scale)

    def _detection_at(self, position: QPoint) -> int:
        """The smallest box under the cursor, so a box inside another can still be reached."""
        if self._photo is None:
            return -1
        photo_rect = self._photo_rect()
        rects = [(index, self._box_rect(detection, photo_rect)) for index, detection in enumerate(self._detections)]
        under_cursor = [(rect.width() * rect.height(), index) for index, rect in rects if rect.contains(position)]
        return min(under_cursor)[1] if under_cursor else -1

    def _draw_detections(self, painter: QPainter) -> None:
        photo_rect = self._photo_rect()
        # The highlighted detection goes last, so that it is on top.
        order = sorted(range(len(self._detections)), key=lambda index: index == self._highlighted)
        items = [(self._detections[index], self._box_rect(self._detections[index], photo_rect), index) for index in order]

        # Every tag goes above every box, so that no box cuts through a label.
        for detection, box, index in items:
            self._set_emphasis(painter, index)
            self._draw_box(painter, box, detection.label, index == self._highlighted)
        for detection, box, index in items:
            self._set_emphasis(painter, index)
            self._draw_tag(painter, box, detection, photo_rect)
        painter.setOpacity(1.0)

    def _set_emphasis(self, painter: QPainter, index: int) -> None:
        dimmed = self._highlighted >= 0 and index != self._highlighted
        painter.setOpacity(self._opacity * (DIMMED_ALPHA if dimmed else 1.0))

    @staticmethod
    def _draw_box(painter: QPainter, box: QRectF, label: str, highlighted: bool) -> None:
        painter.setBrush(Qt.BrushStyle.NoBrush)
        # A dark edge keeps the box visible on any part of a photo.
        painter.setPen(QPen(QColor(theme.INK), 5 if highlighted else 4))
        painter.drawRect(box)
        painter.setPen(QPen(QColor(theme.CLASS_COLOURS[label]), 3 if highlighted else 2))
        painter.drawRect(box)

    def _draw_tag(self, painter: QPainter, box: QRectF, detection: Detection, photo_rect: QRectF) -> None:
        caption = f"{detection.label} {detection.score:.2f}"
        painter.setFont(self._tag_font)
        width = QFontMetrics(self._tag_font).horizontalAdvance(caption) + 2 * TAG_PADDING
        # Above the box, or inside it when there is no room above. Always within the photo.
        x = min(box.left(), photo_rect.right() - width)
        y = box.top() - TAG_HEIGHT if box.top() - TAG_HEIGHT >= photo_rect.top() else box.top()
        tag = QRectF(x, y, width, TAG_HEIGHT)
        painter.fillRect(tag, QColor(theme.CLASS_COLOURS[detection.label]))
        painter.setPen(QColor(theme.INK))
        painter.drawText(tag, Qt.AlignmentFlag.AlignCenter, caption)

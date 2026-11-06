"""Paints a close-up of a solderless breadboard, the surface the photo sits on."""

from PySide6.QtCore import QPointF, QRectF, QSize, Qt
from PySide6.QtGui import QColor, QFont, QPainter, QPen, QPixmap

from app.ui import theme

# Vertical layout in units of the hole pitch, top to bottom, as on a real board.
BOARD_ROWS = 19
TOP_RAIL = (1, 2)
UPPER_STRIP = dict(zip("abcde", (4, 5, 6, 7, 8)))
LOWER_STRIP = dict(zip("fghij", (11, 12, 13, 14, 15)))
BOTTOM_RAIL = (17, 18)
NUMBER_ROWS = (3.1, 15.9)
CHANNEL_CENTRE = 9.5
CHANNEL_HEIGHT = 1.8

HOLE_SIZE = 0.3
COLLAR_SIZE = 0.46
RAIL_GROUP = 6  # Rail holes come in groups of five, with a gap after each group


def channel_rect(size: QSize) -> QRectF:
    """The groove down the middle of the board."""
    pitch = size.height() / BOARD_ROWS
    return QRectF(0, (CHANNEL_CENTRE - CHANNEL_HEIGHT / 2) * pitch, size.width(), CHANNEL_HEIGHT * pitch)


def paint_breadboard(size: QSize, pixel_ratio: float) -> QPixmap:
    pixmap = QPixmap(size * pixel_ratio)
    pixmap.setDevicePixelRatio(pixel_ratio)
    pixmap.fill(QColor(theme.BOARD))

    painter = QPainter(pixmap)
    painter.setRenderHint(QPainter.RenderHint.Antialiasing)
    pitch = size.height() / BOARD_ROWS
    columns = int(size.width() / pitch) - 1
    margin = (size.width() - (columns - 1) * pitch) / 2  # Centres the columns

    painter.fillRect(channel_rect(size), QColor(theme.BOARD_SHADE))
    _draw_rail_lines(painter, size, pitch)

    for column in range(1, columns + 1):
        x = margin + (column - 1) * pitch
        rail_rows = (*TOP_RAIL, *BOTTOM_RAIL) if column % RAIL_GROUP else ()
        for row in (*rail_rows, *UPPER_STRIP.values(), *LOWER_STRIP.values()):
            _draw_hole(painter, x, row * pitch, pitch)
        if column % 5 == 0:
            _draw_number(painter, x, pitch, column)

    _draw_row_letters(painter, size, pitch, margin)
    painter.end()
    return pixmap


def _draw_hole(painter: QPainter, x: float, y: float, pitch: float) -> None:
    for colour, size in ((theme.BOARD_SHADE, COLLAR_SIZE), (theme.HOLE, HOLE_SIZE)):
        side = size * pitch
        painter.setPen(Qt.PenStyle.NoPen)
        painter.setBrush(QColor(colour))
        painter.drawRoundedRect(QRectF(x - side / 2, y - side / 2, side, side), side * 0.2, side * 0.2)


def _draw_rail_lines(painter: QPainter, size: QSize, pitch: float) -> None:
    """The red and blue lines that mark each pair of power rails."""
    for y, colour in ((0.45, theme.RAIL_RED), (2.55, theme.RAIL_BLUE), (16.45, theme.RAIL_RED), (18.55, theme.RAIL_BLUE)):
        painter.setPen(QPen(QColor(colour), max(2.0, 0.06 * pitch)))
        painter.drawLine(QPointF(0, y * pitch), QPointF(size.width(), y * pitch))


def _marking_font(pitch: float) -> QFont:
    font = QFont(theme.DATA_FONTS)
    font.setPixelSize(max(9, round(0.26 * pitch)))
    return font


def _draw_number(painter: QPainter, x: float, pitch: float, column: int) -> None:
    """A moulded column number, above the upper strip and below the lower one."""
    painter.setFont(_marking_font(pitch))
    painter.setPen(QColor(theme.MOULD))
    for row in NUMBER_ROWS:
        painter.drawText(QRectF(x - pitch / 2, (row - 0.5) * pitch, pitch, pitch), Qt.AlignmentFlag.AlignCenter, str(column))


def _draw_row_letters(painter: QPainter, size: QSize, pitch: float, margin: float) -> None:
    """The moulded row letters, down both edges of the board."""
    painter.setFont(_marking_font(pitch))
    painter.setPen(QColor(theme.MOULD))
    for letter, row in {**UPPER_STRIP, **LOWER_STRIP}.items():
        for x in (0, size.width() - margin):
            painter.drawText(QRectF(x, (row - 0.5) * pitch, margin, pitch), Qt.AlignmentFlag.AlignCenter, letter)

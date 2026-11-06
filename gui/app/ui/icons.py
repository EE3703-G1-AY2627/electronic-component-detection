"""Vector icons, recoloured to match the theme. The outline icons are from Lucide (ISC licence)."""

from PySide6.QtCore import QByteArray, QRectF, Qt
from PySide6.QtGui import QIcon, QPainter, QPixmap
from PySide6.QtSvg import QSvgRenderer

RENDER_SIZE = 64

_OUTLINE = (
    '<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 24 24" fill="none" stroke="{colour}" '
    'stroke-width="2" stroke-linecap="round" stroke-linejoin="round">{paths}</svg>'
)

_SVGS = {
    "upload": _OUTLINE.replace("{paths}", (
        '<path d="M10.3 21H5a2 2 0 0 1-2-2V5a2 2 0 0 1 2-2h14a2 2 0 0 1 2 2v10l-3.1-3.1a2 2 0 0 0-2.814.014L6 21"/>'
        '<path d="m14 19.5 3-3 3 3"/><path d="M17 22v-5.5"/><circle cx="9" cy="9" r="2"/>'
    )),
    "detect": _OUTLINE.replace("{paths}", (
        '<path d="M3 7V5a2 2 0 0 1 2-2h2"/><path d="M17 3h2a2 2 0 0 1 2 2v2"/>'
        '<path d="M21 17v2a2 2 0 0 1-2 2h-2"/><path d="M7 21H5a2 2 0 0 1-2-2v-2"/>'
        '<circle cx="12" cy="12" r="3"/><path d="m16 16-1.9-1.9"/>'
    )),
    # A PCB fiducial: the alignment mark that assembly machines look for.
    "fiducial": (
        '<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 24 24" fill="none">'
        '<circle cx="12" cy="12" r="10.5" stroke="{colour}" stroke-width="1.5"/>'
        '<circle cx="12" cy="12" r="5.5" fill="{colour}"/></svg>'
    ),
}


def _render(name: str, colour: str) -> QPixmap:
    renderer = QSvgRenderer(QByteArray(_SVGS[name].replace("{colour}", colour).encode()))
    pixmap = QPixmap(RENDER_SIZE, RENDER_SIZE)
    pixmap.fill(Qt.GlobalColor.transparent)
    painter = QPainter(pixmap)
    renderer.render(painter, QRectF(0, 0, RENDER_SIZE, RENDER_SIZE))
    painter.end()
    return pixmap


def icon(name: str, colour: str, disabled_colour: str | None = None) -> QIcon:
    result = QIcon(_render(name, colour))
    if disabled_colour:
        result.addPixmap(_render(name, disabled_colour), QIcon.Mode.Disabled)
    return result

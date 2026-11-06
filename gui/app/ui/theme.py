"""
Design tokens and the application stylesheet.

The palette is the lab bench the detector was built for: solder-mask panels, ENIG gold controls,
silkscreen text and a breadboard stage. The class colours keep the hues of the report's figures.
"""

from string import Template

# Solder mask
MASK_DEEP = "#071F1A"
MASK = "#0B2C25"
MASK_RAISED = "#123D33"
TRACE = "#2A6353"

# Silkscreen
SILK = "#F3F6EE"
SILK_DIM = "#A9C7BB"
SILK_FAINT = "#7FA396"

# ENIG gold
GOLD = "#E3B24C"
GOLD_BRIGHT = "#F2C76E"
GOLD_DEEP = "#C4923A"
ON_GOLD = "#1C1403"

# Breadboard
BOARD = "#EFE9DA"
BOARD_SHADE = "#DED6C3"
HOLE = "#4F4B43"
MOULD = "#6E6959"
RAIL_RED = "#C9412F"
RAIL_BLUE = "#2E5FA9"
INK = "#14170F"

# Status and class colours
ALERT = "#FF8A7A"
CLASS_COLOURS = {"LED": "#FF6B5E", "Resistor": "#5AB0FF", "Capacitor": "#4BE08A"}

DISPLAY_FONTS = ["Bahnschrift", "Segoe UI", "Helvetica Neue", "Arial"]
DATA_FONTS = ["Cascadia Mono", "Consolas", "Menlo", "Courier New"]


def _css_families(families: list[str]) -> str:
    return ", ".join(f'"{family}"' for family in families)


_STYLESHEET = Template("""
* { font-family: $display; font-size: 14px; color: $silk; outline: none; }
QMainWindow { background: $mask_deep; }
QFrame#rail { background: $mask; }
QFrame#trace { background: $trace; }
QLabel, QWidget#segments { background: transparent; }
QWidget#segments { border: 1px solid $trace; border-radius: 5px; }

QLabel[role="title"] { font-size: 21px; font-weight: 600; }
QLabel[role="section"] { font-size: 12px; font-weight: 600; color: $silk_dim; }
QLabel[role="caption"] { font-size: 12px; color: $silk_dim; }
QLabel[role="error"] { font-size: 12px; color: $alert; }
QLabel[role="data"] { font-family: $data; font-size: 12px; color: $silk_dim; }
QLabel[role="data"][active="true"] { color: $silk; font-weight: 600; }
QLabel[role="count"] { font-family: $data; font-size: 20px; font-weight: 600; }
QLabel[role="value"] { font-family: $data; font-size: 18px; font-weight: 600; color: $gold; }
QLabel[role="step"] { font-family: $data; }

QPushButton {
    background: $mask_raised; border: 1px solid $trace; border-radius: 5px; padding: 10px 14px; font-weight: 600;
}
QPushButton:hover { border-color: $gold; }
QPushButton:pressed { background: $mask_deep; }
QPushButton:focus { border: 2px solid $gold; }

QPushButton#primary { background: $gold; border: 2px solid $gold; color: $on_gold; padding: 12px 14px; font-size: 15px; }
QPushButton#primary:hover { background: $gold_bright; border-color: $gold_bright; }
QPushButton#primary:pressed { background: $gold_deep; border-color: $gold_deep; }
QPushButton#primary:focus { border-color: $silk; }
QPushButton#primary:disabled { background: $mask_raised; border-color: $trace; color: $silk_faint; }

QPushButton#segment { background: transparent; border: none; border-radius: 4px; padding: 9px 4px; color: $silk_dim; }
QPushButton#segment:hover { color: $silk; }
QPushButton#segment:focus { border: 2px solid $gold; }
QPushButton#segment:checked { background: $silk; color: $mask_deep; }

QPushButton#step { padding: 0; min-width: 24px; max-width: 24px; min-height: 24px; max-height: 24px; font-family: $data; }

QPushButton#chip { background: transparent; border-radius: 4px; padding: 4px 8px; font-size: 12px; font-weight: 400; color: $silk_dim; }
QPushButton#chip:hover { color: $silk; }
QPushButton#chip:focus { border: 2px solid $gold; }

QSlider::groove:horizontal { height: 4px; background: $trace; border-radius: 2px; }
QSlider::sub-page:horizontal { background: $gold; border-radius: 2px; }
QSlider::handle:horizontal { width: 16px; margin: -7px 0; background: $gold; border: 1px solid $on_gold; border-radius: 9px; }
QSlider::handle:horizontal:hover { background: $gold_bright; }
QSlider::handle:horizontal:focus { background: $silk; }

QScrollArea { background: $mask; border: none; }
QListWidget { background: transparent; border: none; }
QListWidget::item { border-radius: 4px; }
QListWidget::item:hover, QListWidget::item:selected { background: $mask_raised; }

QScrollBar:vertical { background: transparent; width: 8px; }
QScrollBar::handle:vertical { background: $trace; border-radius: 4px; min-height: 24px; }
QScrollBar::add-line:vertical, QScrollBar::sub-line:vertical, QScrollBar::add-page:vertical, QScrollBar::sub-page:vertical { height: 0; background: none; }

QProgressBar { background: transparent; border: none; }
QProgressBar::chunk { background: $gold; }
QToolTip { background: $mask_deep; border: 1px solid $trace; color: $silk; }
""")


def stylesheet() -> str:
    return _STYLESHEET.substitute(
        display=_css_families(DISPLAY_FONTS),
        data=_css_families(DATA_FONTS),
        mask_deep=MASK_DEEP,
        mask=MASK,
        mask_raised=MASK_RAISED,
        trace=TRACE,
        silk=SILK,
        silk_dim=SILK_DIM,
        silk_faint=SILK_FAINT,
        gold=GOLD,
        gold_bright=GOLD_BRIGHT,
        gold_deep=GOLD_DEEP,
        on_gold=ON_GOLD,
        alert=ALERT,
    )

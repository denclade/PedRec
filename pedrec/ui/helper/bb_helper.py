"""Overlay of the detections in the image view (QPainter, coordinates already in widget pixels)."""
import math
import os
from typing import Dict, List, Optional

import numpy as np
from qtpy import QtSvg
from qtpy.QtCore import Qt, QRectF
from qtpy.QtGui import QPen, QPainter, QColor, QFont, QFontMetrics, QBrush, QPixmap

from pedrec.models.constants.action_mappings import ACTION
from pedrec.models.constants.class_mappings import COCO_CLASSES
from pedrec.ui import theme
from pedrec.utils.bb_helper import get_img_coordinates_from_bb, get_bb_class_idx

UI_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
_EYE_RENDERER = None
_EYE_PIXMAPS: Dict[int, QPixmap] = {}
_FONT_METRICS: Dict[str, QFontMetrics] = {}
_STATIC_PAINT = None
LABEL_FONT = QFont("Sans Serif", 9, QFont.Weight.DemiBold)
ACTION_FONT = QFont("Sans Serif", 8)
MAX_ACTION_LABELS = 4


def sees_camera(head_orientation: np.ndarray) -> bool:
    """Head turned towards the camera (theta / phi in radians, as the original "sees car" flag)."""
    theta, phi = math.degrees(head_orientation[0]), math.degrees(head_orientation[1])
    return 208 <= phi <= 332 and 40 <= theta <= 160


def _eye_renderer():
    global _EYE_RENDERER
    if _EYE_RENDERER is None:
        _EYE_RENDERER = QtSvg.QSvgRenderer(os.path.join(UI_DIR, "eye.svg"))
    return _EYE_RENDERER


def _eye_pixmap(size: int) -> QPixmap:
    """Renders eye.svg once per pixel size instead of re-rasterizing the SVG on every person and frame."""
    key = max(1, int(round(size)))
    pixmap = _EYE_PIXMAPS.get(key)
    if pixmap is None:
        pixmap = QPixmap(key, key)
        pixmap.fill(Qt.GlobalColor.transparent)
        with QPainter(pixmap) as p:
            _eye_renderer().render(p, QRectF(0, 0, key, key))
        _EYE_PIXMAPS[key] = pixmap
    return pixmap


def _font_metrics(font: QFont) -> QFontMetrics:
    key = font.key()
    metrics = _FONT_METRICS.get(key)
    if metrics is None:
        metrics = QFontMetrics(font)
        _FONT_METRICS[key] = metrics
    return metrics


def _static_paint():
    global _STATIC_PAINT
    if _STATIC_PAINT is None:
        panel_chip = QColor(theme.PANEL)
        panel_chip.setAlpha(215)
        obj_chip = QColor(theme.PANEL)
        obj_chip.setAlpha(200)
        muted = QColor(theme.TEXT_MUTED)
        _STATIC_PAINT = {
            "label_text": QColor(theme.LABEL_TEXT),
            "accent": QColor(theme.ACCENT),
            "muted": muted,
            "chip_bg": QBrush(panel_chip),
            "obj_chip_bg": QBrush(obj_chip),
            "obj_pen": QPen(muted, 1, Qt.PenStyle.DashLine),
        }
    return _STATIC_PAINT


def _scaled_rect(bb: np.ndarray, scale_factor: float) -> QRectF:
    tl_x, tl_y, br_x, br_y = get_img_coordinates_from_bb(bb)
    inv_scale = 1.0 / scale_factor
    return QRectF(tl_x * inv_scale, tl_y * inv_scale, (br_x - tl_x) * inv_scale,
                  (br_y - tl_y) * inv_scale)


def _chip(painter: QPainter, x: float, y: float, text: str, font: QFont, background, foreground: QColor,
          icon: bool = False) -> QRectF:
    """Rounded text label with its bottom left corner at (x, y). Returns its rectangle."""
    metrics = _font_metrics(font)
    height = metrics.height() + 4
    icon_size = height - 4 if icon else 0
    width = metrics.horizontalAdvance(text) + 10 + (icon_size + 4 if icon else 0)
    rect = QRectF(x, y - height, width, height)
    painter.setPen(Qt.PenStyle.NoPen)
    painter.setBrush(background if isinstance(background, QBrush) else QBrush(background))
    painter.drawRoundedRect(rect, 3, 3)
    painter.setFont(font)
    painter.setPen(foreground)
    text_rect = rect.adjusted(5, 0, -5 - (icon_size + 4 if icon else 0), 0)
    painter.drawText(text_rect, Qt.AlignmentFlag.AlignVCenter | Qt.AlignmentFlag.AlignLeft, text)
    if icon:
        painter.drawPixmap(int(round(rect.right() - icon_size - 4)), int(round(rect.top() + 2)),
                           _eye_pixmap(icon_size))
    return rect


def draw_human_box(painter: QPainter, bb: np.ndarray, uid: int, selected: bool, scale_factor: float):
    """Track colored bb, filled when selected (drawn below the skeleton)."""
    color = theme.track_color(uid)
    painter.setRenderHint(QPainter.RenderHint.Antialiasing, True)
    if selected:
        fill = QColor(color)
        fill.setAlpha(40)
        painter.setBrush(QBrush(fill))
    else:
        painter.setBrush(Qt.BrushStyle.NoBrush)
    painter.setPen(QPen(color, 3 if selected else 1.5))
    painter.drawRoundedRect(_scaled_rect(bb, scale_factor), 3, 3)


def draw_human_labels(painter: QPainter, bb: np.ndarray, uid: int, score: float, scale_factor: float,
                      actions: Optional[List[ACTION]] = None, action_probabilities: Optional[np.ndarray] = None,
                      action_list: Optional[List[ACTION]] = None, sees_camera_icon: bool = False,
                      action_indices: Optional[Dict[ACTION, int]] = None):
    """Label above the bb (track id, score, "sees the camera" icon) and the recognized actions below it."""
    static = _static_paint()
    color = theme.track_color(uid)
    rect = _scaled_rect(bb, scale_factor)
    painter.setRenderHint(QPainter.RenderHint.Antialiasing, True)
    label = f"#{uid}  {int(round(score * 100))}%" if uid is not None and uid >= 0 else f"{int(round(score * 100))}%"
    background = QColor(color)
    background.setAlpha(230)
    _chip(painter, rect.left(), rect.top() - 2, label, LABEL_FONT, background, static["label_text"],
          sees_camera_icon)
    if actions:
        y = rect.bottom() + 2
        line_height = _font_metrics(ACTION_FONT).height() + 4
        shown = actions[:MAX_ACTION_LABELS]
        for action in shown:
            text = action.name.lower().replace("_", " ")
            if action_probabilities is not None:
                idx = action_indices.get(action) if action_indices is not None else (
                    action_list.index(action) if action_list is not None and action in action_list else None
                )
                if idx is not None:
                    text += f"  {action_probabilities[idx]:.2f}"
            y = _chip(painter, rect.left(), y + line_height, text, ACTION_FONT, static["chip_bg"],
                      static["accent"]).bottom() + 2
        if len(actions) > len(shown):  # all of them are listed in the action chart
            _chip(painter, rect.left(), y + line_height, f"+{len(actions) - len(shown)} more", ACTION_FONT,
                  static["chip_bg"], static["muted"])


def draw_object(painter: QPainter, bb: np.ndarray, scale_factor: float):
    """Other detected objects: thin neutral box with the class name."""
    static = _static_paint()
    rect = _scaled_rect(bb, scale_factor)
    painter.setRenderHint(QPainter.RenderHint.Antialiasing, True)
    painter.setBrush(Qt.BrushStyle.NoBrush)
    painter.setPen(static["obj_pen"])
    painter.drawRect(rect)
    class_idx = get_bb_class_idx(bb)
    name = COCO_CLASSES[class_idx] if 0 <= class_idx < len(COCO_CLASSES) else str(class_idx)
    _chip(painter, rect.left(), rect.top() - 1, name, ACTION_FONT, static["obj_chip_bg"], static["muted"])

import math

import numpy as np
from qtpy.QtCore import Qt, QPointF, QLineF
from qtpy.QtGui import QPen, QPainter, QColor, QPolygonF, QBrush

from pedrec.models.constants.skeleton_pedrec import SKELETON_PEDREC_LIMB_COLORS, SKELETON_PEDREC, SKELETON_PEDREC_JOINT_COLORS

_LIMB_GROUPS = None
_JOINT_OUTLINE_PEN = None
_JOINT_BRUSHES = None


def _get_skeleton_paint_cache():
    global _LIMB_GROUPS, _JOINT_OUTLINE_PEN, _JOINT_BRUSHES
    if _LIMB_GROUPS is None:
        # Group limbs by color so each color needs only one setPen + drawLines call.
        # FlatCap avoids Qt's slow CPU bezier cap stroker; the joint circles cover the limb endpoints.
        by_color = {}
        for idx, (a, b) in enumerate(SKELETON_PEDREC):
            color = SKELETON_PEDREC_LIMB_COLORS[idx]
            by_color.setdefault((color.r, color.g, color.b), []).append((a, b))
        _LIMB_GROUPS = tuple(
            (QPen(QColor(r, g, b, 230), 2.5, Qt.PenStyle.SolidLine, Qt.PenCapStyle.FlatCap), tuple(pairs))
            for (r, g, b), pairs in by_color.items()
        )
        _JOINT_OUTLINE_PEN = QPen(QColor(20, 22, 26, 200), 1)
        unique_brushes = {}
        brushes = []
        for color in SKELETON_PEDREC_JOINT_COLORS:
            key = (color.r, color.g, color.b)
            brush = unique_brushes.get(key)
            if brush is None:
                brush = QBrush(QColor(color.r, color.g, color.b, 255))
                unique_brushes[key] = brush
            brushes.append(brush)
        _JOINT_BRUSHES = tuple(brushes)
    return _LIMB_GROUPS, _JOINT_OUTLINE_PEN, _JOINT_BRUSHES


def draw_skeleton(painter: QPainter, skeleton_orig: np.ndarray, min_joint_score: float = 0.3,
                  scale_factor: float = 1.0):
    """Limbs in the left / right colors of the skeleton, joints as small dots with a dark outline."""
    limb_groups, joint_outline_pen, joint_brushes = _get_skeleton_paint_cache()
    inv_scale = 1.0 / scale_factor
    coords = (skeleton_orig[:, :2] * inv_scale).tolist()
    scores = skeleton_orig[:, 2].tolist()
    min_pair_score = 2.0 * min_joint_score
    painter.setRenderHint(QPainter.RenderHint.Antialiasing, True)
    for pen, pairs in limb_groups:
        lines = [
            QLineF(coords[a][0], coords[a][1], coords[b][0], coords[b][1])
            for a, b in pairs
            if scores[a] + scores[b] > min_pair_score
        ]
        if lines:
            painter.setPen(pen)
            painter.drawLines(lines)
    painter.setPen(joint_outline_pen)
    last_brush = None
    for idx, score in enumerate(scores):
        if score > min_joint_score:
            brush = joint_brushes[idx]
            if brush is not last_brush:
                painter.setBrush(brush)
                last_brush = brush
            x, y = coords[idx]
            painter.drawEllipse(QPointF(x, y), 3, 3)


def orientation_direction(phi: float):
    """
    Image direction of a ground plane orientation phi (radians): 0 = right, 90 deg = away from the camera (up),
    270 deg = towards the camera (down); the ellipse is flattened as seen by a camera looking slightly down.
    """
    return math.cos(phi), -math.sin(phi) * 0.45


def draw_orientation(painter: QPainter, orientation: np.ndarray, center: np.ndarray, color: QColor,
                     radius: float = 18):
    """Orientation (phi) as an arrow on a flattened ground ellipse around ``center`` (widget pixels)."""
    phi = float(orientation[1])
    cx, cy = float(center[0]), float(center[1])
    painter.setRenderHint(QPainter.RenderHint.Antialiasing, True)
    ellipse_color = QColor(color)
    ellipse_color.setAlpha(110)
    painter.setPen(QPen(ellipse_color, 1.2))
    painter.setBrush(Qt.BrushStyle.NoBrush)
    painter.drawEllipse(QPointF(cx, cy), radius, radius * 0.45)
    dx, dy = orientation_direction(phi)
    tip = QPointF(cx + dx * radius * 1.35, cy + dy * radius * 1.35)
    painter.setPen(QPen(color, 2.2, Qt.PenStyle.SolidLine, Qt.PenCapStyle.RoundCap))
    painter.drawLine(QPointF(cx, cy), tip)
    angle = math.atan2(tip.y() - cy, tip.x() - cx)
    head = QPolygonF([tip,
                      QPointF(tip.x() - 7 * math.cos(angle - 0.45), tip.y() - 7 * math.sin(angle - 0.45)),
                      QPointF(tip.x() - 7 * math.cos(angle + 0.45), tip.y() - 7 * math.sin(angle + 0.45))])
    painter.setPen(Qt.PenStyle.NoPen)
    painter.setBrush(QBrush(color))
    painter.drawPolygon(head)

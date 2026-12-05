from typing import List, Optional

import numpy as np
from qtpy.QtCore import Qt, QRectF
from qtpy.QtGui import QBrush, QColor, QFont, QFontMetrics, QPainter, QPen
from qtpy.QtWidgets import QWidget

from pedrec.models.constants.action_mappings import ACTION
from pedrec.ui import theme

_TICKS = (0.0, 0.25, 0.5, 0.75, 1.0)


class ActionsBarChartView(QWidget):
    """Horizontal bars with the action probabilities of the selected person; recognized actions are highlighted."""

    def __init__(self, parent=None, **_kwargs):
        super().__init__(parent)
        self.setMinimumSize(220, 160)
        self.action_list: List[ACTION] = []
        self._labels: List[str] = []
        self._threshold: Optional[float] = None
        self._values: Optional[np.ndarray] = None
        self._active: List[bool] = []
        self._label_width = 72
        self._cleared = True

        self._font = QFont("Sans Serif", 8)
        self._axis_font = QFont("Sans Serif", 7)
        self._bg_color = QColor(theme.PANEL)
        self._text_muted = QColor(theme.TEXT_MUTED)
        self._text_active = QColor(theme.TEXT)
        self._axis_pen = QPen(QColor(theme.PANEL_BORDER), 1)
        grid_color = QColor(theme.TEXT_MUTED)
        grid_color.setAlpha(30)
        self._grid_pen = QPen(grid_color, 1)
        self._threshold_pen = QPen(QColor(theme.ACCENT), 1, Qt.PenStyle.DashLine)
        self._active_brush = QBrush(QColor(theme.ACCENT))
        self._inactive_brush = QBrush(QColor(theme.INACTIVE))

    def initialize_actions_chart(self, action_list: List[ACTION], threshold: Optional[float] = None):
        self.action_list = list(action_list)
        self._labels = [action.name.lower().replace("_", " ") for action in self.action_list]
        self._threshold = threshold
        self._values = np.zeros(len(self.action_list), dtype=np.float32)
        self._active = [False] * len(self.action_list)
        self._cleared = True
        metrics = QFontMetrics(self._font)
        max_w = max((metrics.horizontalAdvance(label) for label in self._labels), default=48)
        self._label_width = max_w + 10
        self.update()

    def set_actions(self, action_probabilities: np.ndarray, active_actions: Optional[List[ACTION]] = None):
        if not self.action_list or action_probabilities is None:
            return
        self._values = np.asarray(action_probabilities, dtype=np.float32)
        active_set = set(active_actions or ())
        self._active = [action in active_set for action in self.action_list]
        self._cleared = False
        self.update()

    def clear_data(self):
        if self._cleared or not self.action_list:
            return
        self._values = np.zeros(len(self.action_list), dtype=np.float32)
        self._active = [False] * len(self.action_list)
        self._cleared = True
        self.update()

    def paintEvent(self, event):
        with QPainter(self) as painter:
            painter.fillRect(self.rect(), self._bg_color)
            count = len(self._labels)
            if count == 0:
                return
            pad_top, pad_right, pad_bottom = 6, 12, 20
            plot_left = min(self._label_width, max(40, self.width() // 2))
            plot_w = max(1.0, self.width() - plot_left - pad_right)
            plot_h = max(1.0, self.height() - pad_top - pad_bottom)
            plot_bottom = pad_top + plot_h

            # vertical grid & x-axis ticks
            painter.setFont(self._axis_font)
            for tick in _TICKS:
                x = plot_left + tick * plot_w
                if tick > 0.0:
                    painter.setPen(self._grid_pen)
                    painter.drawLine(int(round(x)), pad_top, int(round(x)), int(round(plot_bottom)))
                painter.setPen(self._text_muted)
                painter.drawText(QRectF(x - 18, plot_bottom + 2, 36, 14),
                                 Qt.AlignmentFlag.AlignHCenter | Qt.AlignmentFlag.AlignTop, f"{tick:g}")

            # axes
            painter.setPen(self._axis_pen)
            painter.drawLine(plot_left, pad_top, plot_left, int(round(plot_bottom)))
            painter.drawLine(plot_left, int(round(plot_bottom)), int(round(plot_left + plot_w)), int(round(plot_bottom)))

            # bars and y-axis labels
            row_h = plot_h / count
            bar_h = max(2.0, row_h * 0.65)
            bar_margin = (row_h - bar_h) * 0.5
            painter.setFont(self._font)
            values = self._values
            active = self._active
            for i, label in enumerate(self._labels):
                row_y = pad_top + i * row_h
                is_active = active[i] if i < len(active) else False
                painter.setPen(self._text_active if is_active else self._text_muted)
                painter.drawText(QRectF(4, row_y, plot_left - 10, row_h),
                                 Qt.AlignmentFlag.AlignVCenter | Qt.AlignmentFlag.AlignRight, label)
                val = float(values[i]) if values is not None and i < len(values) else 0.0
                if val > 0.0:
                    clamped = 1.0 if val > 1.0 else val
                    painter.setPen(Qt.PenStyle.NoPen)
                    painter.setBrush(self._active_brush if is_active else self._inactive_brush)
                    painter.drawRect(QRectF(plot_left + 1, row_y + bar_margin, clamped * (plot_w - 1), bar_h))

            # threshold line
            if self._threshold is not None and 0.0 <= self._threshold <= 1.0:
                tx = int(round(plot_left + self._threshold * plot_w))
                painter.setPen(self._threshold_pen)
                painter.drawLine(tx, pad_top, tx, int(round(plot_bottom)))

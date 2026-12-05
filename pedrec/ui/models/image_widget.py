from typing import Dict, List, Optional

import numpy as np
from qtpy import QtGui
from qtpy.QtCore import Qt, Signal, QPointF, QRectF
from qtpy.QtWidgets import QLabel, QSizePolicy, QWidget

from pedrec.models.constants.action_mappings import ACTION
from pedrec.models.constants.skeleton_pedrec import SKELETON_PEDREC_JOINT
from pedrec.models.data_structures import ImageSize
from pedrec.models.human import Human
from pedrec.ui import theme
from pedrec.ui.helper.bb_helper import draw_human_box, draw_human_labels, draw_object, sees_camera
from pedrec.ui.helper.skeleton_helper import draw_skeleton, draw_orientation
from pedrec.ui.models.pedrec_ui_config import PedRecUIConfig
from pedrec.utils.bb_helper import get_img_coordinates_from_bb, get_human_bb_from_joints


class ImageWidget(QLabel):
    """Video frame (centered, aspect ratio kept) with the detections drawn on top."""
    human_selected = Signal(int)

    def __init__(self, parent: QWidget = None, img_size: ImageSize = None, text: str = None):
        super().__init__(parent)
        self.img_size = img_size  # set by PedRecApp.init_img_view
        if text is not None:
            self.setText(text)
        self.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.setMinimumSize(320, 180)
        self.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Expanding)
        self._frame: Optional[QtGui.QPixmap] = None
        self.selected_human_uid: Optional[int] = None
        self.humans: List[Human] = []
        self.object_bbs: Optional[np.ndarray] = None
        self._action_list: Optional[List[ACTION]] = None
        self._action_indices: Optional[Dict[ACTION, int]] = None
        self.scale_factor = 1.0
        self.offset = QPointF(0, 0)
        self.cfg: PedRecUIConfig = None
        self._panel_color = QtGui.QColor(theme.PANEL)
        self.zoom_view = None  # magnifier (pedrec.ui.models.zoom_view), set by PedRecApp

    @property
    def action_list(self) -> Optional[List[ACTION]]:
        return self._action_list

    @action_list.setter
    def action_list(self, value: Optional[List[ACTION]]):
        self._action_list = value
        self._action_indices = {action: idx for idx, action in enumerate(value)} if value is not None else None

    def pixmap(self) -> QtGui.QPixmap:
        return self._frame if self._frame is not None else super().pixmap()

    def setPixmap(self, pixmap: QtGui.QPixmap):
        # Store the frame directly instead of calling QLabel.setPixmap(), which triggers updateGeometry()
        # layout recalculations on every single frame.
        self._frame = pixmap
        self.update()

    def _resolve_auto_selection(self, humans: List[Human]) -> bool:
        """
        Selects the first human if nothing is selected yet or the selected one is gone (e.g. new track ids after a
        jump in the video); an explicit deselection (-1) is kept. Returns True if the selection changed.
        """
        if len(humans) > 0 and self.selected_human_uid != -1 and \
                all(human.uid != self.selected_human_uid for human in humans):
            self.selected_human_uid = humans[0].uid
            return True
        return False

    def set_humans(self, humans: List[Human]):
        self.humans = humans
        if self._resolve_auto_selection(humans):
            self.human_selected.emit(self.selected_human_uid)

    def set_object_bbs(self, object_bbs: np.ndarray):
        self.object_bbs = object_bbs

    def set_frame(self, pixmap: QtGui.QPixmap, humans: List[Human], object_bbs: Optional[np.ndarray]) -> Optional[int]:
        """Updates frame, detections and auto-selection in one step with a single repaint."""
        self._frame = pixmap
        self.humans = humans
        self.object_bbs = object_bbs
        self._resolve_auto_selection(humans)
        self.update()
        return self.selected_human_uid

    def _fit_size(self, pixmap: QtGui.QPixmap):
        pw, ph = pixmap.width(), pixmap.height()
        ww, wh = self.width(), self.height()
        if pw <= 0 or ph <= 0 or ww <= 0 or wh <= 0:
            return 0.0, 0.0
        scale = min(ww / pw, wh / ph)
        return pw * scale, ph * scale

    def paintEvent(self, event):
        pixmap = self._frame
        if pixmap is None or pixmap.isNull():
            return super().paintEvent(event)
        scaled_w, scaled_h = self._fit_size(pixmap)
        if scaled_w <= 0 or scaled_h <= 0:
            return
        with QtGui.QPainter(self) as painter:
            painter.fillRect(self.rect(), self._panel_color)
            # next to the docked magnifier the video is left aligned, otherwise centered
            docked = self._zoom_docked()
            x_offset = 0.0 if docked else (self.width() - scaled_w) / 2.0
            self.offset = QPointF(x_offset, (self.height() - scaled_h) / 2.0)
            src_width = self.img_size.width if self.img_size is not None else pixmap.width()
            self.scale_factor = src_width / scaled_w
            painter.translate(self.offset)
            # Scale directly into the target rect instead of allocating a scaled QPixmap copy every frame.
            painter.setRenderHint(QtGui.QPainter.RenderHint.SmoothPixmapTransform, True)
            painter.drawPixmap(QRectF(0.0, 0.0, scaled_w, scaled_h), pixmap,
                               QRectF(0.0, 0.0, pixmap.width(), pixmap.height()))
            if self.cfg.show_object_bb and self.object_bbs is not None and self.object_bbs.shape[0] > 0:
                for object_bb in self.object_bbs:
                    draw_object(painter, object_bb, self.scale_factor)
            for human in self.humans:
                self._draw_human(painter, human)
            self._draw_magnified_region(painter, docked)

    def _zoom_docked(self) -> bool:
        return self.zoom_view is not None and self.zoom_view.isVisible() and \
            self.zoom_view.window() is self.window()

    def _draw_magnified_region(self, painter: QtGui.QPainter, docked: bool):
        """Marks the region shown in the magnifier and connects it with the docked magnifier (inset style)."""
        zoom = self.zoom_view
        if zoom is None or zoom.region is None or zoom.frame is None:
            return
        color = QtGui.QColor(zoom.color)
        region = QRectF(zoom.region.x() / self.scale_factor, zoom.region.y() / self.scale_factor,
                        zoom.region.width() / self.scale_factor, zoom.region.height() / self.scale_factor)
        painter.setRenderHint(QtGui.QPainter.RenderHint.Antialiasing, True)
        if docked:
            lens = zoom.lens_rect()
            top = self.mapFromGlobal(zoom.mapToGlobal(lens.topRight().toPoint()))
            bottom = self.mapFromGlobal(zoom.mapToGlobal(lens.bottomRight().toPoint()))
            edge = -self.offset.x()
            top_y, bottom_y = top.y() - self.offset.y(), bottom.y() - self.offset.y()
            funnel = QtGui.QPolygonF([QPointF(edge, top_y), region.topLeft(), region.bottomLeft(),
                                      QPointF(edge, bottom_y)])
            fill = QtGui.QColor(color)
            fill.setAlpha(28)
            painter.setPen(Qt.PenStyle.NoPen)
            painter.setBrush(QtGui.QBrush(fill))
            painter.drawPolygon(funnel)
            line = QtGui.QColor(color)
            line.setAlpha(140)
            painter.setPen(QtGui.QPen(line, 1))
            painter.drawLine(QPointF(edge, top_y), region.topLeft())
            painter.drawLine(QPointF(edge, bottom_y), region.bottomLeft())
        painter.setBrush(Qt.BrushStyle.NoBrush)
        painter.setPen(QtGui.QPen(color, 1.5, Qt.PenStyle.DashLine))
        painter.drawRoundedRect(region, 6, 6)

    def _draw_human(self, painter: QtGui.QPainter, human: Human):
        selected = self.selected_human_uid is not None and self.selected_human_uid == human.uid
        bb = get_human_bb_from_joints(human.skeleton_2d, max_x_val=self.img_size.width,
                                      max_y_val=self.img_size.height, confidence=human.score, class_idx=0)
        color = theme.track_color(human.uid)
        if self.cfg.show_human_bb:
            draw_human_box(painter, bb, human.uid, selected, self.scale_factor)
        if self.cfg.show_pose_2d:
            draw_skeleton(painter, human.skeleton_2d, scale_factor=self.scale_factor)
        if human.orientation is not None:
            if self.cfg.show_body_orientation_2d:
                draw_orientation(painter, human.orientation[0],
                                 human.skeleton_2d[SKELETON_PEDREC_JOINT.hip_center.value] / self.scale_factor,
                                 color, radius=22)
            if self.cfg.show_head_orientation_2d:
                draw_orientation(painter, human.orientation[1],
                                 human.skeleton_2d[SKELETON_PEDREC_JOINT.nose.value] / self.scale_factor,
                                 color, radius=12)
        if self.cfg.show_human_bb or self.cfg.show_actions:
            draw_human_labels(painter, bb, human.uid, human.score, self.scale_factor,
                              actions=human.actions if self.cfg.show_actions else None,
                              action_probabilities=human.action_probabilities, action_list=self._action_list,
                              sees_camera_icon=self.cfg.show_sees_car_flag and human.orientation is not None
                              and sees_camera(human.orientation[1]),
                              action_indices=self._action_indices)

    def mousePressEvent(self, event):
        click_pos = event.position() if hasattr(event, 'position') else QPointF(event.pos())
        click_x = (click_pos.x() - self.offset.x()) * self.scale_factor
        click_y = (click_pos.y() - self.offset.y()) * self.scale_factor
        selected_human_uid = -1
        for human in self.humans:
            tl_x, tl_y, br_x, br_y = get_img_coordinates_from_bb(human.bb)
            if tl_x <= click_x <= br_x and tl_y <= click_y <= br_y:
                selected_human_uid = human.uid
                break
        self.selected_human_uid = selected_human_uid
        self.human_selected.emit(selected_human_uid)

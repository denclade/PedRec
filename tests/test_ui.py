"""Tests for the PyQt6 UI widgets, vectorized 3D plot helpers and threaded LiveSource."""
import os
import threading
import time

import numpy as np
import pytest

from pedrec.models.constants.action_mappings import ACTION
from pedrec.models.constants.skeleton_pedrec import SKELETON_PEDREC, SKELETON_PEDREC_JOINTS
from pedrec.models.data_structures import ImageSize
from pedrec.models.human import Human
from pedrec.ui.frame_source import LiveSource


class _FakeCapture:
    """In-memory VideoCapture stub that yields numbered BGR frames."""

    def __init__(self, frames, delay: float = 0.0, block_after_last: bool = False):
        self._frames = list(frames)
        self._idx = 0
        self._delay = delay
        self._block_after_last = block_after_last
        self.released = threading.Event()
        self._stop_block = threading.Event()

    def read(self):
        if self._delay > 0:
            time.sleep(self._delay)
        if self._idx < len(self._frames):
            frame = self._frames[self._idx]
            self._idx += 1
            return True, frame
        if self._block_after_last:
            self._stop_block.wait(timeout=2.0)
        return False, None

    def release(self):
        self._stop_block.set()
        self.released.set()


def test_live_source_drops_stale_frames_and_converts_bgr_to_rgb():
    # Each frame encodes its index in the red channel (BGR index 2)
    frames = [np.full((16, 24, 3), [0, 0, i], dtype=np.uint8) for i in range(1, 9)]
    gate = threading.Event()

    class _GatedCapture(_FakeCapture):
        def read(self):
            if self._idx == len(self._frames):
                gate.set()
                self._stop_block.wait(timeout=2.0)
                return False, None
            return super().read()

    cap = _GatedCapture(frames)
    source = LiveSource(0, ImageSize(12, 8), mirror=False, fps=30.0, capture=cap)
    try:
        assert gate.wait(timeout=2.0), "capture thread did not drain frames in time"
        frame = source.get(0)
        assert frame is not None
        assert frame.shape == (8, 12, 3)
        # BGR [0, 0, 8] -> RGB [8, 0, 0]: intermediate frames 1..7 were dropped
        assert int(frame[0, 0, 0]) == 8
        assert int(frame[0, 0, 2]) == 0
    finally:
        source.stop()
    assert cap.released.is_set()


def test_live_source_eof_returns_none_and_releases():
    cap = _FakeCapture([])
    source = LiveSource(0, ImageSize(16, 12), mirror=False, capture=cap)
    try:
        assert source.get(0) is None
    finally:
        source.stop()
    assert cap.released.is_set()


@pytest.fixture(scope="module")
def qapp():
    os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
    os.environ.setdefault("QT_API", "pyqt6")
    pytest.importorskip("qtpy")
    from qtpy.QtCore import Qt
    from qtpy.QtWidgets import QApplication

    app = QApplication.instance()
    if app is None:
        QApplication.setAttribute(Qt.ApplicationAttribute.AA_ShareOpenGLContexts)
        app = QApplication([])
    return app


def _sample_human(uid: int = 1, cx: float = 200.0, cy: float = 150.0) -> Human:
    num_joints = len(SKELETON_PEDREC_JOINTS)
    sk2d = np.column_stack([
        np.linspace(cx - 25, cx + 25, num_joints),
        np.linspace(cy - 50, cy + 50, num_joints),
        np.full(num_joints, 0.9),
    ]).astype(np.float32)
    sk3d = np.column_stack([
        np.linspace(-200, 200, num_joints),
        np.linspace(-400, 400, num_joints),
        np.linspace(-100, 100, num_joints),
        np.full(num_joints, 0.9),
    ]).astype(np.float32)
    ori = np.array([[1.5, 4.7], [1.6, 4.7]], dtype=np.float32)
    actions = [ACTION.STAND, ACTION.WALK]
    probs = np.array([0.85, 0.72, 0.1], dtype=np.float32)
    return Human(
        bb=np.array([cx, cy, 80.0, 140.0, 0.95, 0.0], dtype=np.float32),
        skeleton_2d=sk2d,
        skeleton_3d=sk3d,
        orientation=ori,
        uid=uid,
        actions=actions,
        action_probabilities=probs,
    )


def test_plot_helper_vectorized_positions_and_empty_case(qapp):
    from pedrec.ui.helper.plot_helper import get_joint_positions, get_limb_positions

    num_joints = len(SKELETON_PEDREC_JOINTS)
    sk = np.zeros((num_joints, 4), dtype=np.float32)
    sk[:, :3] = np.arange(num_joints * 3, dtype=np.float32).reshape(num_joints, 3)
    sk[:, 3] = 0.9
    sk[0, 3] = 0.1  # below default min_score 0.3

    joints, joint_colors = get_joint_positions(sk, min_score=0.3)
    assert joints.shape == (num_joints - 1, 3)
    assert joint_colors.shape == (num_joints - 1, 4)
    assert joints.dtype == np.float32

    expected_limbs = sum(1 for a, b in SKELETON_PEDREC if a != 0 and b != 0)
    limbs, limb_colors = get_limb_positions(sk, min_score=0.3)
    assert limbs.shape == (2 * expected_limbs, 3)
    assert limb_colors.shape == (2 * expected_limbs, 4)

    empty_sk = np.zeros((num_joints, 4), dtype=np.float32)
    ej, ejc = get_joint_positions(empty_sk, min_score=0.3)
    el, elc = get_limb_positions(empty_sk, min_score=0.3)
    assert ej.shape == (0, 3) and ejc.shape == (0, 4)
    assert el.shape == (0, 3) and elc.shape == (0, 4)


def test_actions_bar_chart_view_paints_and_clears(qapp):
    from pedrec.ui.models.actions_bar_chart_view import ActionsBarChartView

    chart = ActionsBarChartView()
    action_list = [ACTION.STAND, ACTION.WALK, ACTION.JOG]
    chart.initialize_actions_chart(action_list, threshold=0.7)
    chart.resize(300, 180)

    chart.set_actions(np.array([0.85, 0.4, 0.05], dtype=np.float32), [ACTION.STAND])
    pm = chart.grab()
    assert not pm.isNull()
    assert chart._active == [True, False, False]

    chart.clear_data()
    assert chart._cleared is True
    assert np.all(chart._values == 0)
    # Second clear is an idempotent no-op
    chart.clear_data()
    assert chart._cleared is True


def test_image_widget_set_frame_paint_and_click_selection(qapp):
    from qtpy.QtCore import QPointF, Qt
    from qtpy.QtGui import QImage, QMouseEvent, QPixmap
    from pedrec.ui.models.image_widget import ImageWidget
    from pedrec.ui.models.pedrec_ui_config import PedRecUIConfig

    widget = ImageWidget()
    widget.img_size = ImageSize(640, 360)
    widget.cfg = PedRecUIConfig()
    widget.action_list = [ACTION.STAND, ACTION.WALK, ACTION.JOG]
    widget.resize(640, 360)

    img = np.full((360, 640, 3), 120, dtype=np.uint8)
    pixmap = QPixmap.fromImage(QImage(img.data, 640, 360, 640 * 3, QImage.Format.Format_RGB888))
    h1 = _sample_human(uid=7, cx=200.0, cy=180.0)
    h2 = _sample_human(uid=11, cx=480.0, cy=180.0)
    objects = np.array([[100.0, 100.0, 60.0, 40.0, 0.85, 2.0]], dtype=np.float32)

    emitted = []
    widget.human_selected.connect(emitted.append)

    # set_frame auto-selects first human without emitting a duplicate selection signal
    uid = widget.set_frame(pixmap, [h1, h2], objects)
    assert uid == 7
    assert emitted == []
    assert not widget.pixmap().isNull()

    rendered = widget.grab()
    assert not rendered.isNull()
    assert widget.scale_factor == pytest.approx(1.0)

    # Clicking inside h2 selects uid 11 and emits once
    click_pos = QPointF(widget.offset.x() + 480.0 / widget.scale_factor,
                        widget.offset.y() + 180.0 / widget.scale_factor)
    ev = QMouseEvent(QMouseEvent.Type.MouseButtonPress, click_pos, Qt.MouseButton.LeftButton,
                     Qt.MouseButton.LeftButton, Qt.KeyboardModifier.NoModifier)
    widget.mousePressEvent(ev)
    assert widget.selected_human_uid == 11
    assert emitted == [11]

    # Explicit deselection (-1) is preserved across subsequent frames
    widget.selected_human_uid = -1
    assert widget.set_frame(pixmap, [h1, h2], objects) == -1


def test_mainwindow_ui_loads_with_native_actions_chart(qapp):
    from qtpy import uic
    from qtpy.QtWidgets import QMainWindow
    import pedrec.ui.qt_icon_resources  # noqa: F401
    from pedrec.ui.models.actions_bar_chart_view import ActionsBarChartView

    win = QMainWindow()
    ui_path = os.path.join(os.path.dirname(os.path.dirname(__file__)), "pedrec", "ui", "mainwindow.ui")
    uic.loadUi(ui_path, win)
    assert isinstance(win.actions_bar_chart_view, ActionsBarChartView)
    win.close()


def test_image_widget_resizes_with_window_and_player_bar_stays_compact(qapp):
    from qtpy import uic
    from qtpy.QtCore import QObject, Signal
    from qtpy.QtGui import QImage, QPixmap
    from qtpy.QtWidgets import QHBoxLayout, QMainWindow
    import pedrec.ui.qt_icon_resources  # noqa: F401
    from pedrec.ui.models.pedrec_ui_config import PedRecUIConfig
    from pedrec.ui.models.player_bar import PlayerBar
    from pedrec.ui.models.zoom_view import ZoomView

    class _DummyWorker(QObject):
        position_changed = Signal(int, int)
        playing_changed = Signal(bool)
        seekable = True

        def replay(self):
            pass

        def skip_seconds(self, _s):
            pass

        def step(self, _d):
            pass

        def toggle_play(self):
            pass

        def seek(self, _i):
            pass

    win = QMainWindow()
    ui_path = os.path.join(os.path.dirname(os.path.dirname(__file__)), "pedrec", "ui", "mainwindow.ui")
    uic.loadUi(ui_path, win)
    win.grid.setRowStretch(1, 3)
    win.grid.setRowStretch(3, 2)
    for col in range(3):
        win.grid.setColumnStretch(col, 1)
    zoom = ZoomView(win)
    win.verticalLayout_2.removeWidget(win.img_view)
    video_row = QHBoxLayout()
    video_row.addWidget(zoom, 1)
    video_row.addWidget(win.img_view, 4)
    win.verticalLayout_2.insertLayout(0, video_row, 1)
    bar = PlayerBar(_DummyWorker(), win)
    win.verticalLayout_2.addWidget(bar)

    img = np.zeros((1080, 1920, 3), dtype=np.uint8)
    pm = QPixmap.fromImage(QImage(img.data, 1920, 1080, 1920 * 3, QImage.Format.Format_RGB888))
    win.img_view.img_size = ImageSize(1920, 1080)
    win.img_view.cfg = PedRecUIConfig()
    win.img_view.set_frame(pm, [], np.zeros((0, 6), dtype=np.float32))
    win.show()

    win.resize(1280, 720)
    qapp.processEvents()
    small_w, small_h = win.img_view._fit_size(pm)
    small_bar_h = bar.height()

    win.resize(2200, 1240)
    qapp.processEvents()
    large_w, large_h = win.img_view._fit_size(pm)
    large_bar_h = bar.height()

    assert large_w > small_w * 1.5
    assert large_h > small_h * 1.5
    assert small_bar_h <= 48 and large_bar_h == small_bar_h
    win.close()

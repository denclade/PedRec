import os
from typing import List

import numpy as np
from qtpy.QtCore import Slot, Qt
from qtpy.QtGui import QImage, QPixmap, QKeySequence, QShortcut
from qtpy.QtWidgets import QApplication, QMainWindow, QLabel, QAction, QStyle, QHBoxLayout, QVBoxLayout
from qtpy import uic

from pedrec.configs.app_config import AppConfig
from pedrec.models.human import Human
from pedrec.ui import theme
from pedrec.ui.models.pedrec_ui_config import PedRecUIConfig
from pedrec.ui.models.player_bar import PlayerBar
from pedrec.ui.models.zoom_view import ZoomView, ZoomWindow
from pedrec.ui.pedrec_worker import PedRecWorker
from pedrec.utils.bb_helper import get_human_bb_from_joints
from pedrec.utils.skeleton_helper_3d import get_human_size_from_skeleton_3d

# Load icons
import pedrec.ui.qt_icon_resources  # noqa: F401

UI_DIR = os.path.dirname(os.path.abspath(__file__))


class PedRecApp(QMainWindow):
    def __init__(self, app: QApplication, worker: PedRecWorker, app_cfg: AppConfig):
        super().__init__()
        theme.apply_theme(app)
        uic.loadUi(os.path.join(UI_DIR, "mainwindow.ui"), self)
        self.cfg_path = os.path.join(UI_DIR, ".ui_cfg.pkl")
        self.cfg = PedRecUIConfig()
        self.cfg.load(self.cfg_path)
        self.app_cfg = app_cfg
        self.selected_human_uid: int = None
        self.humans: List[Human] = []
        self._has_selection = False
        self._last_fps = None
        self._last_persons = None
        self.worker = worker
        self.frame_nr_label = QLabel("Frame -")
        self.fps_label = QLabel("- FPS")
        self.persons_label = QLabel("0 persons")
        self.selection_label = QLabel("no selection")
        pipeline = getattr(worker, "pipeline", None)
        action_thresh = pipeline.cfg.action_thresh if pipeline is not None else None
        self.actions_bar_chart_view.initialize_actions_chart(self.app_cfg.inference.action_list, action_thresh)
        self.init_layout()

        self.init_menu(app)
        self.init_player()
        self.init_status_bar()
        self.init_img_view(app_cfg.inference.img_size)
        self.init_buttons()
        self.__clear_ehpi()
        # self.init_metadata_view()
        self.show()
        self.start_worker(app)

    def init_menu(self, app):
        menu_bar = self.menuBar()
        # File menu
        file_menu = menu_bar.addMenu('&File')
        exit_action = QAction(self.style().standardIcon(QStyle.SP_DialogCancelButton), '&Exit', self)
        exit_action.setShortcut('Esc')
        exit_action.setStatusTip('Exit application')
        exit_action.triggered.connect(app.quit)
        file_menu.addAction(exit_action)
        # Settings menu
        # settings_menu = menu_bar.addMenu('&Settings')
        # show_object_bbs_toggle = QAction('&Show objects', self, checkable=True, checked=True)
        # show_object_bbs_toggle.chec
        # show_object_bbs_toggle.triggered(true)
        # show_object_bbs_toggle.setShortcut('o')
        # show_object_bbs_toggle.setStatusTip('Show object bounding boxes')
        # show_object_bbs_toggle.triggered.connect(self.toggle_show_objects)
        # settings_menu.addAction(show_object_bbs_toggle)


    #######################################################################
    ############################ Buttons ##################################
    #######################################################################

    def init_buttons(self):
        # pose_2d
        self.action_toggle_pose_2d.setChecked(self.cfg.show_pose_2d)
        self.action_toggle_pose_2d.triggered.connect(
            lambda status: self.toggle_button(f'{self.cfg.show_pose_2d=}'.split('=')[0].split('.')[-1],
                                              status))
        
        # object_bb
        self.action_toggle_object_bb.setChecked(self.cfg.show_object_bb)
        self.action_toggle_object_bb.triggered.connect(
            lambda status: self.toggle_button(f'{self.cfg.show_object_bb=}'.split('=')[0].split('.')[-1],
                                              status))
        
        # human_bb
        self.action_toggle_human_bb.setChecked(self.cfg.show_human_bb)
        self.action_toggle_human_bb.triggered.connect(
            lambda status: self.toggle_button(f'{self.cfg.show_human_bb=}'.split('=')[0].split('.')[-1],
                                              status))
        
        # head_orientation_2d
        self.action_toggle_head_orientation_2d.setChecked(self.cfg.show_head_orientation_2d)
        self.action_toggle_head_orientation_2d.triggered.connect(
            lambda status: self.toggle_button(f'{self.cfg.show_head_orientation_2d=}'.split('=')[0].split('.')[-1],
                                              status))

        # body_orientation_2d
        self.action_toggle_body_orientation_2d.setChecked(self.cfg.show_body_orientation_2d)
        self.action_toggle_body_orientation_2d.triggered.connect(
            lambda status: self.toggle_button(f'{self.cfg.show_body_orientation_2d=}'.split('=')[0].split('.')[-1],
                                              status))
        
        # actions
        self.action_toggle_actions.setChecked(self.cfg.show_actions)
        self.action_toggle_actions.triggered.connect(
            lambda status: self.toggle_button(f'{self.cfg.show_actions=}'.split('=')[0].split('.')[-1],
                                              status))
        
        # sees_car
        self.action_toggle_sees_car.setChecked(self.cfg.show_sees_car_flag)
        self.action_toggle_sees_car.triggered.connect(
            lambda status: self.toggle_button(f'{self.cfg.show_sees_car_flag=}'.split('=')[0].split('.')[-1],
                                              status))


    # Button Actions

    def toggle_button(self, property_name: str, active: bool):
        setattr(self.cfg, property_name, active)
        self.cfg.save(self.cfg_path)

    def init_player(self):
        # player controls below the video; keyboard: Space play / pause, Left / Right frame by frame while paused
        # (skip 5 s while playing), Home replay
        self.player_bar = PlayerBar(self.worker, self)
        self.verticalLayout_2.addWidget(self.player_bar)
        for key, slot in ((Qt.Key.Key_Space, self.worker.toggle_play), (Qt.Key.Key_Left, self.player_bar.left),
                          (Qt.Key.Key_Right, self.player_bar.right), (Qt.Key.Key_Home, self.worker.replay)):
            shortcut = QShortcut(QKeySequence(key), self)
            shortcut.setContext(Qt.ShortcutContext.ApplicationShortcut)
            shortcut.activated.connect(slot)

    def init_layout(self):
        # image and 3D pose on top (larger), EHPI / actions / orientation below
        self.grid.setRowStretch(1, 3)
        self.grid.setRowStretch(3, 2)
        for column in range(3):
            self.grid.setColumnStretch(column, 1)
        self.grid.setContentsMargins(4, 4, 4, 4)
        self.img_ehpi.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.img_ehpi.setMinimumSize(1, 1)
        # magnifier of the selected person left of the video (can be popped out into an own window)
        self.zoom_view = ZoomView(self)
        self.zoom_view.pop_out_toggled.connect(self.toggle_zoom_window)
        self.zoom_window = None
        self.verticalLayout_2.removeWidget(self.img_view)
        self.video_row = QHBoxLayout()
        self.video_row.setSpacing(6)
        self.video_row.addWidget(self.zoom_view, 1)
        self.video_row.addWidget(self.img_view, 4)
        self.verticalLayout_2.insertLayout(0, self.video_row, 1)
        self.img_view.zoom_view = self.zoom_view

    def toggle_zoom_window(self):
        if self.zoom_window is not None:
            self.zoom_window.close()  # docks the magnifier again (closed signal)
            return
        self.zoom_window = ZoomWindow()
        layout = QVBoxLayout(self.zoom_window)
        layout.setContentsMargins(0, 0, 0, 0)
        self.video_row.removeWidget(self.zoom_view)
        layout.addWidget(self.zoom_view)
        self.zoom_window.closed.connect(self.dock_zoom_view)
        self.zoom_window.show()
        self.img_view.update()

    def dock_zoom_view(self):
        if self.zoom_window is None:
            return
        window, self.zoom_window = self.zoom_window, None
        window.layout().removeWidget(self.zoom_view)
        self.video_row.insertWidget(0, self.zoom_view, 1)
        self.zoom_view.show()
        window.deleteLater()
        self.img_view.update()

    def init_status_bar(self):
        self.statusBar().addWidget(self.frame_nr_label)
        self.statusBar().addWidget(self.fps_label)
        self.statusBar().addWidget(self.persons_label)
        self.statusBar().addWidget(self.selection_label)

    def init_img_view(self, img_size):
        self.img_view.img_size = img_size
        self.img_view.cfg = self.cfg
        self.img_view.action_list = self.app_cfg.inference.action_list
        self.img_view.human_selected.connect(self.set_selected_human_uid)

    def __update_ehpi(self, ehpi: np.ndarray):
        if ehpi is None:
            return
        ehpi = np.ascontiguousarray(ehpi)
        h, w, ch = ehpi.shape
        qt_img = QImage(ehpi.data, w, h, ch * w, QImage.Format.Format_RGB888)
        # pixel exact (nearest neighbour) scaling to the available space, aspect ratio kept
        pixmap = QPixmap.fromImage(qt_img).scaled(self.img_ehpi.size(), Qt.AspectRatioMode.KeepAspectRatio,
                                                  Qt.TransformationMode.FastTransformation)
        self.img_ehpi.setPixmap(pixmap)

    def __clear_ehpi(self):
        self.img_ehpi.clear()
        self.img_ehpi.setText("no selection")

    # Event Handler
    @Slot(int, np.ndarray, list, np.ndarray, int)
    def update_worker_data(self, frame_nr: int, img: np.ndarray, humans: List[Human], object_bbs: np.ndarray, fps: int):
        # frame nr label:
        self.frame_nr_label.setText(f"Frame {frame_nr:05}")
        self.humans = humans

        # img_view (single atomic update: avoids QLabel layout thrashing and duplicate selection updates)
        h, w, ch = img.shape
        qt_img = QImage(img.data, w, h, ch * w, QImage.Format.Format_RGB888)
        pixmap = QPixmap.fromImage(qt_img)
        self.selected_human_uid = self.img_view.set_frame(pixmap, humans, object_bbs)

        # selected person detail views
        self.update_selected_human(pixmap)

        if fps != self._last_fps:
            self._last_fps = fps
            self.fps_label.setText(f"{fps} FPS")
        num_humans = len(humans)
        if num_humans != self._last_persons:
            self._last_persons = num_humans
            self.persons_label.setText(f"{num_humans} person{'s' if num_humans != 1 else ''}")
        self.worker.frame_consumed()

    @Slot(int)
    def set_selected_human_uid(self, selected_human_uid: int):
        self.selected_human_uid = selected_human_uid
        self.update_selected_human()
        self.img_view.update()

    def __clear_selected_human(self):
        if not self._has_selection:
            return
        self._has_selection = False
        self.skeleton_view.clear()
        self.__clear_ehpi()
        self.body_orientation_view.clear()
        self.selection_label.setText("no selection")
        self.actions_bar_chart_view.clear_data()
        self.zoom_view.clear()

    def update_selected_human(self, frame_pixmap: QPixmap = None):
        if self.selected_human_uid == -1:
            self.__clear_selected_human()
            return

        selected_human = next((human for human in self.humans if human.uid == self.selected_human_uid), None)
        if selected_human is None:
            self.__clear_selected_human()
            return
        self._has_selection = True
        self.__update_ehpi(selected_human.ehpi)
        self.__update_metadata(selected_human)
        if selected_human.skeleton_3d is not None:
            self.__update_skeleton_3d(selected_human)
        else:
            self.skeleton_view.clear()
        if selected_human.orientation is not None:
            self.__update_orientation(selected_human)
        else:
            self.body_orientation_view.clear()
        self.actions_bar_chart_view.set_actions(selected_human.action_probabilities, selected_human.actions)
        img_size = self.app_cfg.inference.img_size
        bb = get_human_bb_from_joints(selected_human.skeleton_2d, max_x_val=img_size.width, max_y_val=img_size.height)
        pixmap = frame_pixmap if frame_pixmap is not None else self.img_view.pixmap()
        if pixmap is not None and not pixmap.isNull():
            self.zoom_view.set_person(pixmap, bb, selected_human.uid)

    def __update_metadata(self, selected_human: Human):
        size = get_human_size_from_skeleton_3d(selected_human.skeleton_3d) if selected_human.skeleton_3d is not None else 0
        size_text = f"{int(size)} mm" if size > 0 else "- mm"
        self.selection_label.setText(f"selected #{selected_human.uid} · score {int(selected_human.score * 100)}% · "
                                     f"size {size_text}")

    def __update_skeleton_3d(self, selected_human: Human):
        self.skeleton_view.add_skeleton(selected_human.skeleton_3d)

    def __update_orientation(self, selected_human: Human):
        ori = selected_human.orientation
        self.body_orientation_view.set_orientation(float(ori[0, 0]), float(ori[0, 1]), float(ori[1, 0]),
                                                   float(ori[1, 1]))

    def start_worker(self, app):
        self.worker.data_updated.connect(self.update_worker_data)
        self.worker.start()
        app.aboutToQuit.connect(self.worker.stop)

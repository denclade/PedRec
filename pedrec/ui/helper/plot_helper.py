from typing import Tuple

import numpy as np
import pyqtgraph.opengl as gl
from qtpy import QtGui

from pedrec.models.constants.skeleton_pedrec import SKELETON_PEDREC_LIMB_COLORS, SKELETON_PEDREC, SKELETON_PEDREC_JOINT_COLORS, \
    SKELETON_PEDREC_JOINTS


def add_floor(view: gl.GLViewWidget, z: float = -1.0, size: float = 3.0):
    """Ground grid below the hip centered skeleton (in m)."""
    from pedrec.ui import theme
    floor = gl.GLGridItem(size=QtGui.QVector3D(size, size, 1))
    floor.setSpacing(0.25, 0.25, 1)
    floor.setColor(QtGui.QColor(theme.PANEL_BORDER))
    floor.translate(0, 0, z)
    view.addItem(floor)
    return floor


_LIMB_PAIRS = np.asarray(SKELETON_PEDREC, dtype=np.intp)
_LIMB_COLORS = np.asarray([c.rgba_float_list for c in SKELETON_PEDREC_LIMB_COLORS], dtype=np.float32)
_JOINT_INDICES = np.arange(len(SKELETON_PEDREC_JOINTS), dtype=np.intp)
_JOINT_COLORS = np.asarray([c.rgba_float_list for c in SKELETON_PEDREC_JOINT_COLORS], dtype=np.float32)


def get_limb_positions(skeleton: np.ndarray, min_score: float = 0.3) -> Tuple[np.ndarray, np.ndarray]:
    """Start / end point pairs of the limbs (GLLinePlotItem mode 'lines') and their colors."""
    scores = skeleton[:, 3]
    valid = (scores[_LIMB_PAIRS[:, 0]] >= min_score) & (scores[_LIMB_PAIRS[:, 1]] >= min_score)
    if not np.any(valid):
        return np.empty((0, 3), dtype=np.float32), np.empty((0, 4), dtype=np.float32)
    pairs = _LIMB_PAIRS[valid]
    limbs = skeleton[pairs, :3].reshape(-1, 3).astype(np.float32, copy=False)
    colors = np.repeat(_LIMB_COLORS[valid], 2, axis=0)
    return limbs, colors


def get_joint_positions(skeleton: np.ndarray, min_score: float = 0.3) -> Tuple[np.ndarray, np.ndarray]:
    valid = skeleton[_JOINT_INDICES, 3] >= min_score
    if not np.any(valid):
        return np.empty((0, 3), dtype=np.float32), np.empty((0, 4), dtype=np.float32)
    idx = _JOINT_INDICES[valid]
    return skeleton[idx, :3].astype(np.float32, copy=False), _JOINT_COLORS[valid]

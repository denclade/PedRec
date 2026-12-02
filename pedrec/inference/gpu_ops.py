"""
Batched, device side replacements for the per person OpenCV / numpy pre- and post-processing of the inference path.

All functions work on CPU and CUDA tensors. They reproduce the original operations:

* ``crop_affine``           == ``cv2.warpAffine(img, trans, size, flags=cv2.INTER_LINEAR)`` (border value 0) per person,
                               followed by ``ToTensor`` + ``Normalize`` (done after sampling, so the zero border is
                               normalized exactly as before)
* ``resize_bilinear``       == ``cv2.resize(img, size)`` (INTER_LINEAR, half pixel centers, no antialiasing)
* ``transform_coords_2d``   == ``affine_transform_coords_2d`` for all persons at once
"""
from typing import Sequence, Tuple

import numpy as np
import torch
import torch.nn.functional as F

from pedrec.models.data_structures import ImageSize
from pedrec.utils.augmentation_helper import get_affine_transforms, compute_bbox_info
from pedrec.utils.bb_helper import bb_to_center_scale

IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)

_base_grid_cache = {}
_norm_cache = {}


def frame_to_tensor(img: np.ndarray, device: torch.device) -> torch.Tensor:
    """HWC uint8 RGB frame -> 1x3xHxW float32 tensor with values in [0, 255] on ``device``."""
    tensor = torch.from_numpy(np.ascontiguousarray(img))
    if device.type == "cuda":
        tensor = tensor.pin_memory().to(device, non_blocking=True)
    return tensor.permute(2, 0, 1).unsqueeze(0).float()


def resize_bilinear(frame: torch.Tensor, size: ImageSize) -> torch.Tensor:
    """Bilinear resize with the same sampling positions as cv2.INTER_LINEAR."""
    return F.interpolate(frame, size=(size.height, size.width), mode="bilinear", align_corners=False,
                         antialias=False)


def _get_base_grid(out_size: ImageSize, device: torch.device) -> torch.Tensor:
    key = (out_size.width, out_size.height, str(device))
    if key not in _base_grid_cache:
        ys, xs = torch.meshgrid(torch.arange(out_size.height, device=device, dtype=torch.float32),
                                torch.arange(out_size.width, device=device, dtype=torch.float32), indexing="ij")
        # homogeneous output pixel coordinates (pixel centers at integer positions, as in OpenCV)
        _base_grid_cache[key] = torch.stack((xs, ys, torch.ones_like(xs)), dim=-1).view(-1, 3)
    return _base_grid_cache[key]


def _get_norm(device: torch.device, mean: Sequence[float], std: Sequence[float]):
    key = (str(device), tuple(mean), tuple(std))
    if key not in _norm_cache:
        mean_t = torch.tensor(mean, device=device).view(1, 3, 1, 1) * 255.0
        std_t = torch.tensor(std, device=device).view(1, 3, 1, 1) * 255.0
        _norm_cache[key] = (mean_t, std_t)
    return _norm_cache[key]


def crop_affine(frame: torch.Tensor, trans_invs: torch.Tensor, out_size: ImageSize,
                mean: Sequence[float] = IMAGENET_MEAN, std: Sequence[float] = IMAGENET_STD) -> torch.Tensor:
    """
    Crops ``B`` persons out of ``frame`` (1x3xHxW, values 0..255).

    :param trans_invs: Bx2x3 affine transforms mapping crop pixel coordinates to frame pixel coordinates (the inverse
        of the transform that would be passed to cv2.warpAffine)
    :return: Bx3x out_size.height x out_size.width normalized model input
    """
    batch = trans_invs.shape[0]
    _, _, height, width = frame.shape
    base_grid = _get_base_grid(out_size, frame.device)  # (h*w, 3)
    src = torch.matmul(base_grid.unsqueeze(0), trans_invs.transpose(1, 2))  # (B, h*w, 2) frame pixel coordinates
    # pixel coordinates -> normalized grid coordinates for align_corners=False
    scale = torch.tensor([2.0 / width, 2.0 / height], device=frame.device)
    grid = (src * scale + scale / 2 - 1).view(batch, out_size.height, out_size.width, 2)
    crops = F.grid_sample(frame.expand(batch, -1, -1, -1), grid, mode="bilinear", padding_mode="zeros",
                          align_corners=False)
    mean_t, std_t = _get_norm(frame.device, mean, std)
    return (crops - mean_t) / std_t


def get_crop_transforms(bbs: Sequence[np.ndarray], input_size: ImageSize) -> Tuple[np.ndarray, np.ndarray]:
    """
    Affine transforms (frame -> crop and crop -> frame, each Bx2x3) for the human bbs, identical to the transforms
    used during training / in the original inference code (bb_to_center_scale + get_affine_transforms).
    """
    trans, trans_invs = [], []
    for bb in bbs:
        center, scale = bb_to_center_scale(bb, input_size)
        t, t_inv = get_affine_transforms(center, scale, 0, input_size, add_inv=True)
        trans.append(t)
        trans_invs.append(t_inv)
    return np.asarray(trans, dtype=np.float32), np.asarray(trans_invs, dtype=np.float32)


def get_bbox_infos(bbs: Sequence[np.ndarray], input_size: ImageSize, img_width: int, img_height: int) -> np.ndarray:
    """CLIFF bbox_info (Bx3 float32) for person bbs in a frame of size (img_width, img_height)."""
    centers, scales = [], []
    for bb in bbs:
        center, scale = bb_to_center_scale(bb, input_size)
        centers.append(center)
        scales.append(scale)
    img_size = np.array([img_width, img_height], dtype=np.float32)
    return compute_bbox_info(np.asarray(centers, dtype=np.float32), np.asarray(scales, dtype=np.float32), img_size)


def transform_coords_2d(coords: torch.Tensor, trans_invs: torch.Tensor) -> torch.Tensor:
    """Applies per person 2x3 affine transforms to Bx J x 2 coordinates."""
    ones = torch.ones_like(coords[..., :1])
    return torch.matmul(torch.cat((coords, ones), dim=-1), trans_invs.transpose(1, 2))

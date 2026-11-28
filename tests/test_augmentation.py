import numpy as np
import pytest
import torch
from torch.utils.data import TensorDataset

from pedrec.datasets.augmentations import half_body_center_scale, color_jitter, random_erasing, UPPER_IDX, \
    LOWER_IDX, HEAD_IDX, TORSO_UPPER_IDX, mask_targets_for_crop
from pedrec.models.data_structures import ImageSize
from pedrec.training.experiments.experiment_dataset_helper import get_dataset_balancing_sampler, \
    get_dataset_sampling_shares


def test_half_body_crop_is_smaller_than_the_person():
    rng = np.random.default_rng(0)
    skeleton = np.zeros((26, 5), dtype=np.float32)
    skeleton[:, 0] = 400 + rng.random(26) * 100
    skeleton[UPPER_IDX, 1] = np.linspace(100, 340, len(UPPER_IDX))  # head to hands
    skeleton[LOWER_IDX, 1] = np.linspace(360, 600, len(LOWER_IDX))  # hips to feet
    skeleton[:, 3] = 1
    result = half_body_center_scale(skeleton, ImageSize(192, 256))
    assert result is not None
    _, scale = result
    assert scale[1] < 500 * 1.25
    skeleton[:, 3] = 0
    assert half_body_center_scale(skeleton, ImageSize(192, 256)) is None


def test_color_jitter_and_random_erasing():
    img = np.full((256, 192, 3), 128, dtype=np.uint8)
    assert color_jitter(img, 0) is img
    jittered = color_jitter(img, 0.5)
    assert jittered.dtype == np.uint8 and jittered.shape == img.shape
    tensor = torch.zeros(3, 256, 192)
    assert torch.count_nonzero(random_erasing(tensor, 1.0)) > 0
    assert torch.count_nonzero(random_erasing(tensor, 0.0)) == 0


def test_dataset_balancing_sampler():
    big, small = TensorDataset(torch.zeros(900)), TensorDataset(torch.ones(100))
    sampler = get_dataset_balancing_sampler([big, small], ["sim", "coco"], {"sim": 1, "coco": 1})
    torch.manual_seed(0)
    indices = torch.tensor(list(iter(sampler)))
    share_small = (indices >= 900).float().mean().item()
    assert 0.4 < share_small < 0.6  # equal probability for both datasets despite the 9:1 size ratio


def test_dataset_weights_apply_per_group():
    """Both SIM files form one group: their weight is split by size instead of counting twice."""
    shares = get_dataset_sampling_shares([300, 100, 1000, 50], ["sim", "sim", "coco", "h36m"],
                                         {"sim": 0.5, "coco": 0.3, "h36m": 0.2, "fit3d": 0.4})
    assert shares == pytest.approx([0.375, 0.125, 0.3, 0.2])  # fit3d is not present: renormalized without it


def test_dataset_weights_reject_unknown_and_missing_names():
    with pytest.raises(ValueError, match="Unknown"):
        get_dataset_sampling_shares([10], ["coco"], {"coco": 1, "cocoo": 1})
    with pytest.raises(ValueError, match="No sampling weight"):
        get_dataset_sampling_shares([10, 10], ["coco", "sim"], {"coco": 1})


def test_mask_targets_for_crop_half_body_and_orientation():
    def make_targets():
        s2d = np.ones((26, 5), dtype=np.float32)
        s3d = np.ones((26, 6), dtype=np.float32)
        ori = np.ones((2, 5), dtype=np.float32)
        return s2d, s3d, ori

    # Full body: everything stays active
    s2d, s3d, ori = make_targets()
    mask_targets_for_crop(s2d, s3d, ori, half_body=False)
    assert np.all(s3d[:, 4] == 1) and np.all(ori[:, 3:] == 1)

    # Upper half-body crop (shoulders + head visible, legs invisible): masks 3D, keeps body & head orientation
    s2d, s3d, ori = make_targets()
    s2d[LOWER_IDX, 3] = 0
    mask_targets_for_crop(s2d, s3d, ori, half_body=True)
    assert np.all(s3d[:, 4] == 0)
    assert np.all(ori[0, 3:] == 1) and np.all(ori[1, 3:] == 1)

    # Lower half-body crop (legs visible, shoulders + head invisible): masks 3D AND both orientations
    s2d, s3d, ori = make_targets()
    s2d[TORSO_UPPER_IDX, 3] = 0
    s2d[HEAD_IDX, 3] = 0
    mask_targets_for_crop(s2d, s3d, ori, half_body=True)
    assert np.all(s3d[:, 4] == 0)
    assert np.all(ori[0, 3:] == 0) and np.all(ori[1, 3:] == 0)

    # Normal crop where head is outside crop but shoulders remain visible: masks head orientation only
    s2d, s3d, ori = make_targets()
    s2d[HEAD_IDX, 3] = 0
    mask_targets_for_crop(s2d, s3d, ori, half_body=False)
    assert np.all(s3d[:, 4] == 1)
    assert np.all(ori[0, 3:] == 1) and np.all(ori[1, 3:] == 0)

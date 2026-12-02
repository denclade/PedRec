from dataclasses import dataclass, field

from pedrec.models.constants.skeleton_pedrec import SKELETON_PEDREC_JOINTS
from pedrec.models.data_structures import ImageSize


@dataclass
class PedRecNetModelConfig:
    input_size: ImageSize = field(default_factory=lambda: ImageSize(width=192, height=256))
    num_joints: int = len(SKELETON_PEDREC_JOINTS)
    backbone: str = "hgnetv2_b3"  # timm model name (PP-HGNetV2-B3, GPU latency oriented, ImageNet SSLD weights)
    neck_channels: int = 256  # top down fusion of the stride 32 / 16 / 8 features (32 x 24)
    simcc_split_ratio: float = 2.0  # sub-pixel 1D bin resolution for 2D SimCC (192*2=384, 256*2=512)
    simcc_3d_bins: int = 256  # 1D bins per axis for root-relative 3D SimCC over [-1500, +1500] mm
    simcc_token_dim: int = 256  # per-joint token dimension for GAU cross-joint attention
    simcc_sigma: float = 6.0  # Gaussian target std (in bins) for the 1D SimCC KL loss
    simcc_gau_layers_2d: int = 1
    simcc_gau_layers_3d: int = 2


@dataclass
class PedRecNetConfig:
    model: PedRecNetModelConfig = field(default_factory=PedRecNetModelConfig)

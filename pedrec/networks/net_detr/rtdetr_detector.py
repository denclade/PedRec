"""
Person / object detection with RT-DETRv2 (Lv et al., "RT-DETRv2: Improved Baseline with Bag-of-Freebies for Real-Time
Detection Transformer", 2024) via Hugging Face transformers (Apache 2.0 weights, e.g. ``PekingU/rtdetr_v2_r18vd``).
DETR style detectors predict a set of boxes, so no NMS is needed.

The frame is resized to a long side of 640 px keeping its aspect ratio (multiples of 32, e.g. 640 x 384 for 16:9):
persons are not squeezed and a 16:9 frame needs ~40% less computation than the 640 x 640 default.
"""
import logging
from typing import List, Optional

import torch

from pedrec.inference import gpu_ops
from pedrec.models.data_structures import ImageSize

logger = logging.getLogger(__name__)


def get_detector_input_size(img_size: ImageSize, long_side: int = 640, multiple: int = 32) -> ImageSize:
    scale = long_side / max(img_size.width, img_size.height)
    width = max(multiple, int(round(img_size.width * scale / multiple)) * multiple)
    height = max(multiple, int(round(img_size.height * scale / multiple)) * multiple)
    return ImageSize(width=width, height=height)


class RTDetrDetector:
    def __init__(self, device: torch.device, model_name: str, half: bool = False,
                 model: Optional[torch.nn.Module] = None, channels_last: bool = False, long_side: int = 640,
                 compile: bool = False):
        """
        :param model_name: Hugging Face hub id or local directory (``from_pretrained``)
        :param model: an already constructed transformers RT-DETR model (tests / offline use)
        """
        if model is None:
            from transformers import AutoModelForObjectDetection
            model = AutoModelForObjectDetection.from_pretrained(model_name)
            logger.info(f"Loaded RT-DETR {model_name}")
        # Keep anchor_image_size and eval_size unset so RT-DETR computes positional embeddings and lru_cache-backed
        # anchors for the actual aspect-ratio-preserving input size (setting eval_size != None in transformers skips
        # AIFI positional embeddings).
        model.config.anchor_image_size = None
        for module in model.modules():
            if hasattr(module, "eval_size"):
                module.eval_size = None
        model = model.to(device).eval()
        if channels_last:
            model = model.to(memory_format=torch.channels_last)
        self._eager_parts = None
        if compile:
            # Compile the heavy ResNet backbone + HybridEncoder (AIFI/FPN/PAN) without wrapping the decoder,
            # whose transformers torch_compilable_check triggers noisy Dynamo Tensor.item() graph-break warnings.
            inner = getattr(model, "model", None)
            if inner is not None and hasattr(inner, "backbone") and hasattr(inner, "encoder"):
                self._eager_parts = (inner, inner.backbone, inner.encoder)
                inner.backbone = torch.compile(inner.backbone)
                inner.encoder = torch.compile(inner.encoder)
            else:
                self._eager_parts = (None, model, None)
                model = torch.compile(model)
        self.model = model
        self.device = device
        self.long_side = long_side
        self.channels_last = channels_last
        self.autocast = half and device.type == "cuda"
        self._compiled = compile
        self._scale_cache: dict = {}

    def _fallback_to_eager(self, exc: Exception):
        logger.warning("RT-DETR torch.compile failed (%s); falling back to eager mode.", exc)
        if self._eager_parts is not None:
            inner, first, second = self._eager_parts
            if inner is not None:
                inner.backbone = first
                inner.encoder = second
            else:
                self.model = first
        self._compiled = False

    def _get_scale(self, img_size: ImageSize, device: torch.device) -> torch.Tensor:
        key = (img_size.width, img_size.height, device)
        scale = self._scale_cache.get(key)
        if scale is None:
            scale = torch.tensor([img_size.width, img_size.height, img_size.width, img_size.height],
                                 dtype=torch.float32, device=device)
            self._scale_cache[key] = scale
        return scale

    def __call__(self, frame: torch.Tensor, img_size: ImageSize, conf_thresh: float) -> List[List[float]]:
        """
        :param frame: 1 x 3 x H x W RGB frame with values in [0, 255] (see gpu_ops.frame_to_tensor)
        :return: bbs (center x, center y, width, height, confidence, COCO class idx, 0 = person) in image pixels
        """
        input_size = get_detector_input_size(img_size, self.long_side)
        pixel_values = gpu_ops.resize_bilinear(frame, input_size) / 255.0  # RT-DETR: no mean / std
        if self.channels_last:
            pixel_values = pixel_values.contiguous(memory_format=torch.channels_last)
        with torch.autocast(device_type=self.device.type, dtype=torch.float16, enabled=self.autocast):
            try:
                outputs = self.model(pixel_values=pixel_values)
            except Exception as exc:
                if not self._compiled:
                    raise
                self._fallback_to_eager(exc)
                outputs = self.model(pixel_values=pixel_values)
        scores, labels = torch.sigmoid(outputs.logits[0].float()).max(dim=1)
        keep = scores > conf_thresh
        boxes = outputs.pred_boxes[0].float()[keep]  # center x, center y, w, h normalized to [0, 1]
        scale = self._get_scale(img_size, boxes.device)
        result = torch.cat((boxes * scale, scores[keep, None], labels[keep, None].float()), dim=1)
        return result.cpu().tolist()

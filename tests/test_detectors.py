import pytest
import torch

from pedrec.models.data_structures import ImageSize


def test_rtdetr_detector_interface():
    transformers = pytest.importorskip("transformers")
    from pedrec.networks.net_detr.rtdetr_detector import RTDetrDetector
    torch.manual_seed(0)
    model = transformers.RTDetrV2ForObjectDetection(transformers.RTDetrV2Config(num_labels=80))
    detector = RTDetrDetector(torch.device("cpu"), "unused", model=model)
    frame = torch.rand(1, 3, 360, 640) * 255
    with torch.inference_mode():
        bbs = detector(frame, ImageSize(640, 360), conf_thresh=0.0)
    assert len(bbs) > 0 and all(len(bb) == 6 for bb in bbs)
    assert all(0 <= bb[5] < 80 for bb in bbs)
    assert all(bb[0] <= 640 and bb[1] <= 360 for bb in bbs)
    with torch.inference_mode():
        assert detector(frame, ImageSize(640, 360), conf_thresh=1.0) == []


def test_rtdetr_detector_scale_cache_and_compile_flag(monkeypatch):
    from types import SimpleNamespace
    from pedrec.networks.net_detr.rtdetr_detector import RTDetrDetector

    class _DummyDetr(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.config = SimpleNamespace(anchor_image_size=(640, 640))
            self.eval_size = (640, 640)
            self.model = torch.nn.Module()
            self.model.backbone = torch.nn.Identity()
            self.model.encoder = torch.nn.Identity()

        def forward(self, pixel_values):
            x = self.model.encoder(self.model.backbone(pixel_values))
            b = x.shape[0]
            return SimpleNamespace(
                logits=torch.full((b, 2, 5), 2.0),
                pred_boxes=torch.tensor([[[0.5, 0.5, 0.25, 0.5], [0.2, 0.3, 0.1, 0.2]]]),
            )

    compiled_models = []
    monkeypatch.setattr(torch, "compile", lambda m, **kw: (compiled_models.append(m), m)[1])

    prev_capture = torch._dynamo.config.capture_scalar_outputs
    detector = RTDetrDetector(torch.device("cpu"), "unused", model=_DummyDetr(), compile=True)
    assert len(compiled_models) == 2  # backbone + encoder, skipping noisy decoder wrapper
    assert torch._dynamo.config.capture_scalar_outputs == prev_capture
    assert detector.model.config.anchor_image_size is None
    assert detector.model.eval_size is None

    frame = torch.zeros(1, 3, 360, 640)
    with torch.inference_mode():
        bbs1 = detector(frame, ImageSize(640, 360), conf_thresh=0.1)
        bbs2 = detector(frame, ImageSize(640, 360), conf_thresh=0.1)
        bbs3 = detector(frame, ImageSize(1280, 720), conf_thresh=0.1)
    assert bbs1 == bbs2
    assert len(detector._scale_cache) == 2
    assert pytest.approx(bbs3[0][:4]) == [640.0, 360.0, 320.0, 360.0]

    # Verify compile failure falls back cleanly to eager backbone/encoder
    class _BoomModule(torch.nn.Module):
        def forward(self, *args, **kwargs):
            raise RuntimeError("inductor failure")

    monkeypatch.setattr(torch, "compile", lambda m, **kw: _BoomModule())
    fallback_det = RTDetrDetector(torch.device("cpu"), "unused", model=_DummyDetr(), compile=True)
    with torch.inference_mode():
        bbs_fb = fallback_det(frame, ImageSize(640, 360), conf_thresh=0.1)
    assert bbs_fb == bbs1
    assert fallback_det._compiled is False

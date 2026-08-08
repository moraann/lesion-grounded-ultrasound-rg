import inspect

import pytest
import torch
from torchvision.models import resnet34

from ultrasound_rg.data.tuc_oracle import VISUAL_SLOT_VALUES
from ultrasound_rg.models.clinical.oracle_roi_b2 import OracleROIB2


@pytest.fixture(scope="module")
def backbone_weights(tmp_path_factory):
    path = tmp_path_factory.mktemp("weights") / "resnet34-test.pth"
    torch.save(resnet34(weights=None).state_dict(), path)
    return path


def test_model_uses_only_frames_and_validity_and_outputs_five_heads(backbone_weights):
    signature = inspect.signature(OracleROIB2.forward)
    assert set(signature.parameters) == {"self", "frames", "frame_valid"}
    model = OracleROIB2(
        backbone_weights=backbone_weights,
        frames_per_cine=3,
        d_model=64,
        temporal_layers=1,
        temporal_heads=4,
        feedforward=128,
    )
    logits = model(
        torch.randn(2, 3, 4, 64, 64),
        torch.tensor([[True, True, True], [True, True, False]]),
    )
    assert set(logits) == set(VISUAL_SLOT_VALUES)
    for slot, values in VISUAL_SLOT_VALUES.items():
        assert logits[slot].shape == (2, len(values))


def test_backbone_is_frozen_and_model_is_engineering_scale(backbone_weights):
    model = OracleROIB2(backbone_weights=backbone_weights)
    counts = model.parameter_counts()
    assert 22_000_000 <= counts["total"] <= 25_000_000
    assert 1_000_000 <= counts["trainable"] <= 3_500_000
    assert all(not parameter.requires_grad for parameter in model.backbone.parameters())
    model.train()
    assert not model.backbone.training


def test_mask_channel_is_initialized_from_rgb_filters(backbone_weights):
    model = OracleROIB2(backbone_weights=backbone_weights)
    weight = model.backbone.conv1.weight.detach()
    assert torch.allclose(weight[:, 3], weight[:, :3].mean(dim=1))

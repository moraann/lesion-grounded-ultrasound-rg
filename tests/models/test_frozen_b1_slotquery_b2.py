import torch

from ultrasound_rg.models.clinical.frozen_b1_slotquery_b2 import FrozenB1SlotQueryB2


def test_forward_preserves_slot_and_selector_shapes() -> None:
    model = FrozenB1SlotQueryB2(frames_per_cine=4, temporal_layers=1)
    output = model(
        torch.randn(2, 4, 3, 512),
        torch.randn(2, 4, 3, 256),
        torch.rand(2, 4, 3),
        torch.ones(2, 4, 3, dtype=torch.bool),
        torch.ones(2, 4, dtype=torch.bool),
    )
    assert output["selector_logits"].shape == (2, 4, 3)
    assert set(output["slot_logits"]) == set(model.slot_order)
    assert all(value.shape[0] == 2 for value in output["slot_logits"].values())


def test_teacher_selection_requires_iou() -> None:
    model = FrozenB1SlotQueryB2(frames_per_cine=2, temporal_layers=1)
    args = (
        torch.randn(1, 2, 3, 512),
        torch.randn(1, 2, 3, 256),
        torch.rand(1, 2, 3),
        torch.ones(1, 2, 3, dtype=torch.bool),
        torch.ones(1, 2, dtype=torch.bool),
    )
    try:
        model(*args, selection_mode="teacher")
    except ValueError as error:
        assert "teacher_ious" in str(error)
    else:
        raise AssertionError("teacher selection accepted missing IoU")

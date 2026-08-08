import torch

from ultrasound_rg.data.tuc_oracle import VISUAL_SLOT_VALUES
from ultrasound_rg.evaluation.clinical_slots import multitask_cross_entropy, summarize_predictions


def test_loss_rejects_non_visual_fields_and_masks_singletons():
    logits = {slot: torch.randn(3, len(values), requires_grad=True) for slot, values in VISUAL_SLOT_VALUES.items()}
    targets = {slot: torch.tensor([0, 1, 0]) for slot in VISUAL_SLOT_VALUES}
    active = {slot: torch.tensor([True] + [False] * (len(values) - 1)) for slot, values in VISUAL_SLOT_VALUES.items()}
    loss, per_slot = multitask_cross_entropy(logits, targets, active_classes=active)
    assert torch.isfinite(loss)
    assert set(per_slot) == set(VISUAL_SLOT_VALUES)
    bad = dict(targets)
    bad["histopath_diagnosis"] = torch.zeros(3, dtype=torch.long)
    try:
        multitask_cross_entropy(logits, bad)
    except ValueError:
        pass
    else:
        raise AssertionError("shortcut target was accepted")


def test_supported_metric_excludes_protocol_unsupported_class():
    predicted = {slot: [0, 0, 1, 1] for slot in VISUAL_SLOT_VALUES}
    targets = {slot: [0, 1, 1, 1] for slot in VISUAL_SLOT_VALUES}
    supported = {slot: [1] for slot in VISUAL_SLOT_VALUES}
    metrics = summarize_predictions(predicted, targets, supported_classes=supported)
    assert metrics["slots"]["shape"]["balanced_accuracy_supported_classes"] == 2 / 3
    assert metrics["slots"]["shape"]["balanced_accuracy_present_classes"] != 2 / 3

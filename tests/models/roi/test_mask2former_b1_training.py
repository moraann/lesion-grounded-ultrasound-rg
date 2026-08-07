import torch

from ultrasound_rg.data.mask2former_b1 import target_masks_to_instance_map


def test_target_masks_to_instance_map_maps_all_lesions_to_class_zero() -> None:
    masks = torch.zeros((2, 8, 10), dtype=torch.uint8)
    masks[0, 1:4, 2:5] = 1
    masks[1, 5:7, 6:9] = 1

    instance_map, mapping = target_masks_to_instance_map(masks)

    assert set(instance_map.reshape(-1).tolist()) == {0, 1, 2}
    assert mapping == {1: 0, 2: 0}


def test_target_masks_to_instance_map_rejects_empty_instance() -> None:
    masks = torch.zeros((1, 8, 10), dtype=torch.uint8)

    try:
        target_masks_to_instance_map(masks)
    except ValueError as exc:
        assert "Empty lesion mask" in str(exc)
    else:
        raise AssertionError("Expected ValueError")

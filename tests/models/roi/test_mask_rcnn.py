from ultrasound_rg.models.roi.mask_rcnn import build_mask_rcnn_b0


def test_mask_rcnn_b0_has_binary_lesion_heads() -> None:
    model = build_mask_rcnn_b0(pretrained=False)

    assert model.roi_heads.box_predictor.cls_score.out_features == 2
    assert model.roi_heads.mask_predictor.mask_fcn_logits.out_channels == 2

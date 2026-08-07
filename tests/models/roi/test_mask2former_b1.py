import torch

from ultrasound_rg.models.roi.mask2former_b1 import decode_topk_queries


def test_decode_topk_preserves_query_identity() -> None:
    class_logits = torch.tensor(
        [[[4.0, 0.0], [0.0, 4.0], [3.0, 0.0], [2.0, 0.0]]]
    )
    mask_logits = torch.arange(16.0).reshape(1, 4, 2, 2)
    query_tokens = torch.arange(12.0).reshape(1, 4, 3)

    decoded = decode_topk_queries(class_logits, mask_logits, query_tokens, top_k=2)

    assert decoded["query_ids"].tolist() == [[0, 2]]
    assert torch.equal(decoded["query_tokens"][0, 0], query_tokens[0, 0])
    assert torch.equal(decoded["query_tokens"][0, 1], query_tokens[0, 2])
    assert decoded["mask_probs"].shape == (1, 2, 2, 2)


def test_decode_topk_rejects_misaligned_queries() -> None:
    class_logits = torch.zeros(1, 4, 2)
    mask_logits = torch.zeros(1, 3, 2, 2)
    query_tokens = torch.zeros(1, 4, 256)

    try:
        decode_topk_queries(class_logits, mask_logits, query_tokens)
    except ValueError as exc:
        assert "Query dimension" in str(exc)
    else:
        raise AssertionError("Expected ValueError")


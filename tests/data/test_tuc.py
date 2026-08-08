from ultrasound_rg.data.tuc import (
    build_cine_index,
    canonical_annot_id,
    rank_metadata_join_keys,
)


def test_canonical_annot_id_only_removes_terminal_underscores():
    assert canonical_annot_id(b"148_") == "148"
    assert canonical_annot_id(" A_B__ ") == "A_B"


def test_build_cine_index_sorts_frames_and_preserves_rows():
    records = build_cine_index(
        [b"2_", b"1_", b"1_", b"2_"],
        [b"1", b"2", b"1", b"2"],
    )
    assert [record.annot_id for record in records] == ["1", "2"]
    assert records[0].frame_numbers == (1, 2)
    assert records[0].row_indices == (2, 1)
    assert records[0].source_order_strictly_increasing is False


def test_rank_join_key_requires_exact_one_to_one_mapping():
    rows = [{"annot_id": "1_", "age": "34"}, {"annot_id": "2_", "age": "50"}]
    ranked = rank_metadata_join_keys(["annot_id", "age"], rows, ["1", "2"])
    assert ranked[0]["column"] == "annot_id"
    assert ranked[0]["exact_one_to_one"] is True


def test_join_key_rejects_duplicate_metadata_ids():
    rows = [{"annot_id": "1_"}, {"annot_id": "1_"}]
    ranked = rank_metadata_join_keys(["annot_id"], rows, ["1", "2"])
    assert ranked[0]["exact_one_to_one"] is False
    assert ranked[0]["duplicate_nonblank_rows"] == 1

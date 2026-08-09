import h5py
import numpy as np
import torch

from ultrasound_rg.data.tuc_frozen_b1 import _read_cache_rows, _stable_seed


def test_temporal_seed_changes_by_epoch_and_is_reproducible() -> None:
    first = _stable_seed(42, 1, "17")
    assert first == _stable_seed(42, 1, "17")
    assert first != _stable_seed(42, 2, "17")
    assert 0 <= first <= torch.iinfo(torch.int64).max
    assert torch.tensor(first, dtype=torch.int64).item() == first


def test_cache_reader_preserves_unsorted_temporal_order_and_repeats(
    tmp_path,
) -> None:
    cache_path = tmp_path / "cache.h5"
    with h5py.File(cache_path, "w") as cache:
        cache.create_dataset(
            "values",
            data=np.arange(30).reshape(10, 3),
        )

    with h5py.File(cache_path, "r") as cache:
        result = _read_cache_rows(
            cache["values"],
            [7, 2, 7, 5],
        )

    np.testing.assert_array_equal(
        result,
        np.asarray(
            [
                [21, 22, 23],
                [6, 7, 8],
                [21, 22, 23],
                [15, 16, 17],
            ]
        ),
    )

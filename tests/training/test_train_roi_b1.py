from __future__ import annotations

import torch
from torch.utils.data import TensorDataset

from scripts.train_roi_b1 import DistributedEvalSampler, resume_config_mismatches


def test_distributed_eval_sampler_has_no_padding_or_duplicates() -> None:
    dataset = TensorDataset(torch.arange(5))
    rank0 = list(DistributedEvalSampler(dataset, rank=0, world_size=2))
    rank1 = list(DistributedEvalSampler(dataset, rank=1, world_size=2))

    assert rank0 == [0, 2, 4]
    assert rank1 == [1, 3]
    assert sorted(rank0 + rank1) == list(range(5))


def test_resume_allows_target_epoch_extension() -> None:
    frozen = {
        "fold": 0,
        "batch_size": 4,
        "world_size": 2,
        "lr": 1e-4,
        "weight_decay": 0.05,
        "max_grad_norm": 0.01,
        "lr_milestones": [20, 27],
        "lr_gamma": 0.1,
        "seed": 42,
        "model_dir": "/models/b1",
        "data_root": "/data/tn3k",
        "hflip": True,
    }
    previous = {**frozen, "epochs": 1}
    current = {**frozen, "epochs": 30}

    assert resume_config_mismatches(previous, current) == []


def test_resume_rejects_training_recipe_change() -> None:
    previous = {
        "fold": 0,
        "batch_size": 4,
        "world_size": 2,
        "lr": 1e-4,
        "weight_decay": 0.05,
        "max_grad_norm": 0.01,
        "lr_milestones": [20, 27],
        "lr_gamma": 0.1,
        "seed": 42,
        "model_dir": "/models/b1",
        "data_root": "/data/tn3k",
        "hflip": True,
    }
    current = {**previous, "batch_size": 2}

    mismatches = resume_config_mismatches(previous, current)

    assert len(mismatches) == 1
    assert mismatches[0].startswith("batch_size:")

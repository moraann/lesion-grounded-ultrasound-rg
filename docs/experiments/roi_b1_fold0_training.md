# B1.2 — TN3K fold0 Mask2Former formal training protocol

This protocol starts after the accepted B1.1c BF16 overfit/resume/validation smoke.

## Frozen experiment contract

- Model: local `facebook-mask2former-swin-small-coco-instance`, adapted to one TN3K lesion class.
- Split: TN3K fold0 train (2303) for optimization; fold0 val (576) for epoch validation.
- Official TN3K test: never constructed or used during B1.2.
- Precision: CUDA BF16 autocast only; no FP16 and no GradScaler.
- Hardware: 2 x RTX 3090 with NCCL DDP.
- Batch: 4 images/GPU, global batch 8.
- Optimizer: AdamW, learning rate `1e-4`, weight decay `0.05`.
- Full-model gradient clipping: max norm `0.01`.
- Schedule: 30 epochs; MultiStepLR milestones 20 and 27, gamma `0.1`.
- Augmentation: paired horizontal flip with probability 0.5.
- Validation: all 576 fold0-val images after every epoch.
- Model selection: highest fold0-val `top1_mask_dice` only.
- Checkpoints: `last.pt` every epoch and `best.pt` on validation-Dice improvement.
- Resume restores model, AdamW, scheduler, completed epoch and best validation Dice.

B1.2a and B1.2b deliberately use the same trainer. The one-epoch pilot is epoch 1 of the
formal run; B1.2b resumes `last.pt` and continues at epoch 2 rather than retraining epoch 1.

## Install

From the repository root:

```bash
unzip -o B1_2_fold0_training.zip
python -m pytest -q
ruff check .
```

Do not add ZIP files or `outputs/` to git.

## B1.2a — one-epoch 2-GPU pilot

Use a fresh output directory for the first launch:

```bash
torchrun --standalone --nproc_per_node=2 scripts/train_roi_b1.py \
  --data-root "/home/lianyu/datasets/ultrasound_public/tn3k/raw/Thyroid Dataset/tn3k" \
  --model-dir "/home/lianyu/models/huggingface/facebook-mask2former-swin-small-coco-instance" \
  --output-dir outputs/b1/fold0_mask2former_swin_s \
  --epochs 1
```

Then run the machine-checkable acceptance gate:

```bash
python scripts/check_b1_2a_pilot.py \
  --output-dir outputs/b1/fold0_mask2former_swin_s
```

The gate must print `B1.2a PILOT PASS`. It checks the 2-GPU/BF16/fold0 recipe, full sample
counts, finite numeric output, checkpoint presence, and uniformly advanced AdamW state.
The magnitude of epoch-1 validation Dice is not a pilot pass/fail criterion.

## B1.2b — continue the same run through epoch 30

Only after the B1.2a gate passes:

```bash
torchrun --standalone --nproc_per_node=2 scripts/train_roi_b1.py \
  --data-root "/home/lianyu/datasets/ultrasound_public/tn3k/raw/Thyroid Dataset/tn3k" \
  --model-dir "/home/lianyu/models/huggingface/facebook-mask2former-swin-small-coco-instance" \
  --output-dir outputs/b1/fold0_mask2former_swin_s \
  --epochs 30 \
  --resume outputs/b1/fold0_mask2former_swin_s/last.pt
```

The resume guard rejects changes to the fold, DDP world size, batch size, optimizer,
gradient clipping, scheduler, seed, data/model roots or augmentation. Raising only the target
epoch count from 1 to 30 is intentionally allowed.

If the job is interrupted after a completed epoch, rerun the same 30-epoch command with
`--resume .../last.pt`. The trainer continues at the next epoch.

## Artifacts and acceptance

The output directory contains:

- `config.json`: resolved run configuration.
- `metrics.jsonl`: one complete fold0-val record per completed epoch.
- `last.pt`: epoch-boundary resume checkpoint.
- `best.pt`: checkpoint with highest fold0-val `top1_mask_dice` so far.
- `run_summary.json`: summary for the most recently completed launch.

Formal B1.2b acceptance requires 30 finite metric rows, `completed_epoch=30`, valid
`best.pt`/`last.pt`, and a sensible validation learning curve. Model/hyperparameter decisions
remain validation-only. Do not run the official TN3K test at the end of B1.2; test evaluation
belongs to the later frozen-model stage.

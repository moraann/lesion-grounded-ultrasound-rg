# B2.1 v3 architecture and data decision

## Decision

TUC is retained for a feasibility and Oracle-ROI upper-bound experiment. It is
not treated as sufficient sole evidence for a deployable five-descriptor model.

The effective independent sample size is 192 nodules, not 17,412 frames. The
frames within a cine are correlated and share one nodule-level label. Public
metadata lacks patient identifiers even though the release contains 192 nodules
from 167 patients, so patient-grouped cross-validation cannot be verified.

Three point-coded descriptor categories have one example in the full dataset:

- composition point 0: 1
- echogenicity point 0: 1
- echogenic-foci point 4: 1

They remain in the output contract and descriptive tables but are masked from
optimization and excluded from the primary checkpoint-selection metric. This is
predeclared support handling, not post-hoc deletion.

## Why v2 was rejected

The v2 model added a four-layer, width-384 temporal Transformer and later
unfroze all of ResNet-34 layer4. Its trainable budget jumped from 7.31M to
20.43M for about 154 training nodules per fold. It also reused the same 16
equally-spaced frames every epoch and pooled one shared cine vector for five
visually different descriptors. Fold0 showed a falling training loss and rising
validation loss, with its best checkpoint before backbone unfreezing.

Absolute ROI center/size geometry was also redundant with the Oracle mask and
could encode acquisition or nodule-size shortcuts. v3 removes it from the model
signature.

## v3 architecture

- A 4-channel ImageNet ResNet-34 encodes grayscale ROI plus Oracle mask.
- ResNet-34 remains frozen, including BatchNorm statistics.
- A zero-initialized residual bottleneck adapter learns limited ultrasound-domain
  correction without modifying 21M backbone parameters.
- Two width-256 temporal Transformer layers model cine context.
- Five learned slot queries attend independently over frames before separate
  descriptor heads. Margin and echogenic foci no longer have to use the same
  temporal average as composition or shape.
- Total model scale remains about 23M parameters; only about 2M are trainable.

This is intentionally an engineering-sized model with a statistically limited
trainable budget. Increasing trainable parameters merely to occupy 24GB VRAM is
not justified by 192 independent labels.

## Training and evaluation

Each training epoch partitions the ordered cine into 16 temporal strata and
draws one frame from each stratum using a deterministic epoch-specific seed.
Validation averages logits from three fixed temporal views (20%, 50%, and 80%
within each stratum). Spatial and intensity augmentation is consistent across a
cine. EMA weights are used for validation.

Training uses one GPU per fold. After fold0 passes a predeclared sanity gate,
the remaining folds run two at a time on the two RTX 3090 GPUs. The final result
is exactly one out-of-fold prediction per nodule plus a nodule-level bootstrap
95% confidence interval.

## Pipeline boundary

B1 epoch-12 best.pt is hash-verified but not used in the B2.1 forward pass.
B2.1 isolates slot learnability with physician masks. B2.2 will replace the
Oracle mask source with cached Top-3 outputs from frozen B1. B1 is not fine-tuned
on the 192 TUC nodules.

## Required next data

A definitive five-descriptor model needs a larger dataset with patient IDs,
patient-level splits, more examples in every ACR descriptor category, and
preferably multi-device or multi-center images. A static-image ACR dataset can
pretrain descriptor heads, while TUC remains valuable for temporal aggregation;
the hospital dataset should be the eventual domain-validating source.

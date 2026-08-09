# B2.1 TUC Oracle-ROI concept baseline

## Scientific question

Given a physician segmentation mask, how well can a cine model recover the five
released ACR TI-RADS descriptor point codes while preserving a clean clinical
concept bottleneck?

This is an Oracle localization experiment. It is deliberately separated from
Frozen-B1 query selection, which becomes B2.2 after this upper bound is stable.

## Learned heads

Only five image-observable, point-coded targets are learned: composition,
echogenicity, shape, margin, and echogenic-foci point sum. The released table does
not preserve the full descriptor semantics for every point code, so results must
be reported as point-code prediction, not as recovered fine-grained descriptors.

No learned head exists for ACR level, C-TIRADS, pathology, age, sex, location, or
physical size. ACR level is calculated from predicted points only as a versioned
rule-layer audit. Location and three sizes remain source fields in the structured
contract, but the Oracle crop cannot support honest primary prediction: laterality
is not reliably visible in the crop, and the HDF5 release provides no pixel spacing
for physical-size recovery after resizing.

## Inputs

Each nodule contributes 16 frames sampled uniformly after numeric `frame_num`
sorting. Short cines use all available frames and masked padding. Each frame is an
expanded GT-mask crop represented as three grayscale channels plus one binary-mask
channel. Six normalized mask-geometry values are concatenated with the frame
feature. An ImageNet ResNet-34 encodes local texture and a four-layer, 384-D
Transformer aggregates time. The model has about 28.6M total parameters. Epochs
1-12 train about 7M new B2 parameters with the visual backbone frozen. From epoch
13, only ResNet-34 layer4 is unfrozen, raising the trainable budget to about 20M;
earlier stages and all BatchNorm statistics remain frozen.

## Validation

The public metadata has no patient ID. The frozen manifest therefore uses balanced
nodule-level five-fold validation and records this limitation explicitly. Outcome
labels may balance fold composition but never reach the Dataset output, model, or
loss. Formal claims must not call this patient-independent validation.

Each fold reports per-head accuracy, balanced accuracy over classes present in the
held-out fold, macro-F1 over present classes, support, and confusion matrices. Rare
point codes with one example are retained and their support is always shown.

## Reproducibility guardrails

- HDF5 frame source order is never trusted; numeric frame order is reconstructed.
- Formal training and smoke both require the verified official ImageNet ResNet-34
  state dictionary; random-backbone formal runs are forbidden.
- Dataset targets and model heads are exact-set checked against the five-head schema.
- Checkpoints store the slot vocabularies and full training configuration.

## Cascade boundary

B2.1 uses Oracle masks and does not run B1 in its forward path. This is an
intentional isolation experiment, not a replacement for the cascade. The frozen
B1 epoch-12 checkpoint is still hash-validated and recorded in every B2.1
checkpoint. B2.2 will run all TUC frames through that exact B1 checkpoint and
cache Top-3 `query_id + score + mask + box + 256-D token` objects before fitting
the same clinical concept layer. B1 remains frozen until B2.2 is stable; any
limited B1 adapter/last-block tuning belongs to B2.3 and requires TN3K ROI
regression checks.

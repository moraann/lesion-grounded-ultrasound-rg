# B1 Mask2Former Offline Starter

## Purpose

B1 is the query-based alternative to the B0 Mask R-CNN ROI baseline. It is
parallel to B0 rather than downstream of it. The target interface is one
lesion candidate mapped to one score, mask, derived ROI and decoder query
token. If B1 is validated, its lesion-query output becomes the preferred
input to later clinical-concept and report-generation modules.

This starter intentionally stops before TN3K fine-tuning. B1.0 verifies the
offline checkpoint, forward pass and exact query/mask/token indexing. B1.1
will replace the COCO classifier with `background/no-object + thyroid nodule`,
add TN3K supervision, DDP training and the unified B0/B1 evaluator.

## Frozen environment contract

- Python: 3.10.20
- PyTorch: 2.6.0+cu124
- TorchVision: 0.21.0+cu124
- Transformers: 4.26.1
- tokenizers: 0.13.3
- huggingface_hub: 0.12.1
- Local pretrained model:
  `/home/lianyu/models/huggingface/facebook-mask2former-swin-small-coco-instance`

The local model directory must contain `config.json`,
`preprocessor_config.json`, and `model.safetensors`. The loader sets Hugging
Face offline environment flags and passes `local_files_only=True`; B1 must not
depend on server access to huggingface.co.

The upstream checkpoint records a Transformers 4.26.0.dev0 Swin backbone.
Using the compatible 4.26.1 release avoids the Swin LayerNorm loading mismatch
observed with Transformers 5.14.1.

## B1.0 acceptance criteria

1. Existing B0 tests remain green.
2. B1 utility tests pass and Ruff reports no errors.
3. The local checkpoint loads without missing learned parameters.
4. One TN3K validation image completes a CUDA forward pass.
5. Class logits, mask logits and decoder tokens share the same query axis.
6. Top-K selection returns query IDs and tokens with stable one-to-one indexing.

No TN3K test image is used during B1.0.


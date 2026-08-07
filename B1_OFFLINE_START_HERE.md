# B1 Offline Start Here

This package supersedes the earlier B1 starter. Extract it at the repository
root. It does not contain model weights and does not overwrite B0 checkpoints.

Before extraction, the pretrained checkpoint should already exist at:

`/home/lianyu/models/huggingface/facebook-mask2former-swin-small-coco-instance`

Install the pinned compatibility dependencies from
`requirements/b1-mask2former.txt`, run the unit tests, then run the single-GPU
smoke script. Keep the official TN3K test split untouched until B1 model
selection is frozen.

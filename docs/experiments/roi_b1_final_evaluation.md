# ROI B1 frozen-test and visualization protocol

The B1 checkpoint is selected exclusively by fold0 validation Top-1 mask Dice.
For the completed 30-epoch run, epoch 12 is the selected checkpoint. The official
614-image TN3K test split is evaluated only after model selection is frozen.

Primary project comparison: B0 and B1 use the same ROI metric contract implemented
in `ultrasound_rg.evaluation.roi`: Top-1 box IoU, Top-1 mask Dice/IoU, Recall@1/3/5
at box IoU >= 0.5, predictions/image at score >= 0.5, and FP/image at score >= 0.5.

Qualitative examples use the same deterministic, approximately evenly-spaced ten
official-test indices as B0: 0, 68, 136, 204, 272, 340, 408, 476, 544, and 613.
No qualitative case is selected based on B1 performance.

The literature reference table is sourced from Gong et al., Computers in Biology
and Medicine (2022), Table 3. It is not a strict leaderboard comparison because the
paper reports 224x224 semantic-segmentation results aggregated over five folds,
whereas the project evaluates a single frozen fold0 model with native-resolution
Top-1 lesion-query masks.

Once official-test metrics have been inspected, B1 hyperparameters are not changed
based on those metrics. Any later model modification is a new experiment/version.

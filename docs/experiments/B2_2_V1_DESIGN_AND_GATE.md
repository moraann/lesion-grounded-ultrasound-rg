# B2.2 v1: frozen-B1 predicted-ROI slot model

This stage replaces the radiologist ROI used by B2.1 with the frozen B1 epoch-12
Mask2Former output. B1 is never updated. Every candidate preserves query ID,
foreground score, mask identity, 256-D query token, and a ResNet-34 feature from
the corresponding predicted-mask crop.

The radiologist mask is prohibited from the B2.2 primary forward path. During
training only, candidate-to-GT IoU supplies a soft target for the Top-K selector.
Validation and OOF checkpoint selection use the learned selector without GT.
The GT-best candidate mode is reported only as an audit of the candidate-set
ceiling.

Each fold warm-starts modules shared with its B2.1 Oracle model: adapter, frame
projection, temporal encoder, slot queries/attention, and slot heads. The new
selector is randomly initialized. This creates a controlled comparison in which
the main change is Oracle ROI versus frozen-B1 ROI.

The final summary pairs all 192 B2.2 OOF predictions with the same B2.1 OOF
nodules and bootstraps the score difference. The result remains limited by
missing patient IDs, rare descriptor classes, and zero-shot TN3K-to-TUC domain
shift.

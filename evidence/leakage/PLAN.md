# PushT test plan

Written before training the heads. The prior xArm result, reward discrepancy and label counts are already known. Local exploratory design, no external preregistration.

## Target

Does the same descriptive ordering recur on a second video dataset? In the pooled result the final-frame classifier must make strictly more correct calls than the average-eight classifier when familiar, and strictly fewer when unfamiliar. Ties do not count. Primary score is accuracy at probability 0.5. Also report familiarity gains, prediction switches, the result for each of three initialization seeds, group omissions and the same-decision analysis with the final epoch. These are sensitivity checks on the same sample. No independent-trial inference. Include an always-negative baseline.

## Scope

Use all 206 demonstrations from lerobot/pusht_image, following the course code's peak next.reward >= 0.5 label, without pooling other releases. This predicts a version-specific label. Another release, lerobot/pusht, agrees on pusher position and actions but its labels all pass that threshold. Do not claim that the label means the task is complete. Check image-level separation from xArm using encoded frame bytes. The training copy is deliberately introduced here.

## Matched comparison

Create 103 pairs with identical outcome, sorting by length after a random tie-break and grouping adjacent clips. Pair lengths may differ because PushT recordings have variable lengths. Randomize orientation and fold allocation with seed 20261219. Distribute the two label groups across ten folds round-robin, continuing the fold count across labels. Reserve the following fold for validation. For every test pair, replace one of the two occurrences of a close-length, same-label training recording with the pair's first member in one model and its second member in the paired model. Each eligible training recording can donate at most one slot. Both fitted heads evaluate both members. Repeat for seeds 0, 1, 2. Both conditions share validation, all slot labels, number of examples and optimizer schedule. Re-run with pairing seed 20261220, preserving all three initialization seeds, for robustness.

## Training

Re-extract features from PushT with the same frozen pretrained ViT as xArm. Use the last classification token for the linear classifier and mean patch features over eight frames for the layer-normalized linear classifier. The uniform sample uses indices floor(i * length / 8) for i = 0..7. Batch size 16, keep short batches, 30 epochs, weighted binary cross entropy, Nesterov SGD with momentum 0.9, weight decay 0.0005, learning rate 0.003, cosine decay, gradient clipping to 1. Select the earliest maximum validation F1 checkpoint. Report the final epoch separately. Seeds, labels and folds are fixed before examining accuracy.

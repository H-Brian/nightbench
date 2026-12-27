# NB-014 · Can GAM reject absent robot events?

All four GAM configurations triggered on 22/22 absent queries; calibrated RGB triggered on 2/22. GAM matched 8–15 of 26 reference intervals and produced 115–222 extra predicted intervals; RGB matched 24 and produced 16 extras. The authors’ main decoder also triggered on 22/22 absent queries in all settings.

Twelve authored 8-second MuJoCo fixture videos, 48 paired queries per setting, 26 reference intervals and 22 absent-event queries; four settings; fixed seconds IoU >=0.3. Twelve engineered clips, one checkpoint, fixed prompts and offline comparison; settings reuse cases. RGB uses calibrated fixture colors and full-rate frames. No independent physical validation, full benchmark replication or general GAM failure claim.

**Decision:** Do not promote GAM as a robot outcome judge on this evidence. Use lightweight task-specific controls and independently timed negatives. Test fall detection separately.

[Full research brief, frozen package and recount](https://github.com/H-Brian/rumi-research/tree/d44ffde39a895358dae1e3e6d3c5270c9859e60c/studies/gam-robot-timing) · [Saved aggregate counts](summary.json). The local registry records derived counts; raw model predictions and weights are not distributed.

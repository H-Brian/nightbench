---
name: Nightbench Inspect field report
about: Share a useful warning, a false alarm, or a missed problem in a recording
title: "[Inspect] "
---

<!-- Everything in this issue will be public. Share a short redacted summary.
Omit private footage, local paths, access tokens, names, and device IDs.
Existing evidence is enough. No new robot run is needed. -->

**What were you deciding?** For example, whether to keep a clip, check a camera name, or investigate a training result.

**What kind of evidence do you have?** Choose any that apply.

- [ ] Synthetic example
- [ ] Recorded data from a physical robot
- [ ] Predictions on saved data
- [ ] Simulator trials
- [ ] Physical robot trials

**Setup** · Robot type, camera roles, frame rate, LeRobot version, and Nightbench revision. A public dataset revision or small synthetic example helps if available.

**Check** · Which options did you use? Give the check name, status, coverage, and any relevant episode or frame number. Replace paths with placeholders.

**Independent evidence** · What did a recording log, a numbered image, a second view, or a manual inspection show? Include any reason you remain unsure.

**Decision** · Did you change anything, keep the recording, or need more evidence? A warning that led nowhere is useful too.

**Optional existing trial results** · For each setting, give the model revision, task, success rule, attempts, successes, and what changed. Separate simulator results from physical attempts. Say how you matched the initial conditions and include failed attempts. Leave this blank if you only inspected recordings or commands.

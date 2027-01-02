# Nightbench toolkit roadmap

[Rumi Robotics](https://rumirobotics.com/) is an independent applied research lab. We combine robotics research, computer science, and mathematics to expand what robots can learn, where they can work, and what they can do for people.

Nightbench is our first product. It starts with a builder’s question. **My robot works some of the time. What should I change next, and how can I tell whether it helped?**

[Inspect](INSPECT.md) checks what was recorded. The experimental [Next planner](experiments/so101-next/) suggests positions to demonstrate. In [Rumi’s camera simulation](https://github.com/H-Brian/rumi-research/tree/main/studies/camera-practice/), four evenly spaced demonstrations matched a plan that first looked for failures, with half the extra robot motion. Use that simple baseline before claiming better recommendations. [Try the practice comparison](https://rumirobotics.com/primer/#budget-lab).

## Current priorities

1. Make the [browser diagnostic](https://rumirobotics.com/diagnose/) easy to run on public datasets. Show which checks ran, what needs review, and what remains unknown.
2. Help builders use [Inspect](INSPECT.md) to verify camera reads, timing, and statistics locally. Preserve the original files and give specific examples to review.
3. Collect [voluntary field reports](https://github.com/H-Brian/nightbench/issues/new?template=inspect.md) about missed problems, false alarms, and decisions that changed. Share reproducible software issues with upstream maintainers.

## How we will measure a useful recommendation

An inspection can uncover a camera error. A practice suggestion can save a demonstration. The larger question is whether either helps a builder meet a stated goal sooner. Track elapsed collection and training time, compute costs, independently verified jobs per hour, interventions per 100 assigned jobs, and cost per successful job. Keep evaluation and recovery time on the clock.

Rumi's [replay](https://github.com/H-Brian/rumi-research/tree/main/studies/useful-performance/) chose the same plan as a simple fixed baseline after inspecting four times as many development outcomes. Start with simple controls. Test any new recommendation on fresh starts against the same budget, including the time to investigate. [See the research plan](https://github.com/H-Brian/rumi-research/blob/main/AGENDA.md#automated-robot-research) and [try the workload comparison](https://rumirobotics.com/primer/#workload-lab). These are research tools. Inspect checks recordings and does not train or operate a robot.

## Candidate capabilities (not shipped)

Use existing data viewers and training infrastructure where appropriate. Keep studies of recovery-demonstration utility, test selection, and policy regression at Rumi Research. Promote a check only when it beats a simple control, is reproducible, and changes a practical builder decision. Any automated recommendation must cite the observed signal, uncertainty, and next test rather than assert a cause. No automatic robot stops or destructive data changes.

## Research at Rumi Robotics

The [lab agenda](https://github.com/H-Brian/rumi-research/blob/main/AGENDA.md) covers data efficiency, learning from failure, evaluation validity, hybrid intelligence, simulation fidelity, and operational performance. New exploratory experiments belong in [H-Brian/rumi-research](https://github.com/H-Brian/rumi-research). Nightbench adopts a check when builders can reproduce it, understand its limitations, and use it to make a decision about their data.

### January 2 · Keep the original stop time

In the [follow-up study](https://github.com/H-Brian/rumi-research/tree/main/studies/robot-progress/), requiring a usable sensor reading at the original stop excluded 76 failures or timeouts and just one success. The apparent success rate went from 43.1% to 54.9%. In a separate comparison with all 350 attempts, shortening the recorded time raised successes per recorded minute by 21.4%. [Compare both changes](https://rumirobotics.com/research/robot-progress/#compare).

For each attempt, save the assignment time, original stop, reviewed endpoint, result, time spent helping or resetting, and time ready for the next job. Mark missing evidence explicitly and keep the assignment in the total. The study illustrates what to log. Nightbench cannot recover events outside the recording.

Save the full recording. Log the final frame chosen by the reviewer separately, along with the reason for the edit. Keep uncertain outcomes distinct from known failures.

In [350 recorded marker attempts](https://github.com/H-Brian/rumi-research/tree/main/studies/marker-evaluation/), reviewers moved the endpoint earlier 297 times. Rumi evaluated images at those reviewed times. A score on that footage leaves open how a system would perform if it had to choose its own stopping point. [Change the scoring rule on the same attempts](https://rumirobotics.com/research/marker-evaluation/#ranking) to see why withheld successes can change which software looks better. The study is separate from Nightbench’s recording checks.

### January 1 · What to keep in a placement recording

Keep the rack, the intended slot and a fixed reference in view after release. Label the final slot independently. In [Rumi’s simulated marker study](https://github.com/H-Brian/rumi-research/tree/main/studies/marker-verification/), a 15° turn made correctly seated square caps look wider. Another cap of the same color could also confuse an area check. [Turn the rack](https://rumirobotics.com/research/marker-verification/) to see why a recording can be intact while a success label is wrong. This is guidance for manual review. Nightbench does not classify marker placements.

### New priority · Verifying robot code written by AI

**December 30 · [Rumi Judge research plan](https://github.com/H-Brian/rumi-research/blob/main/AGENDA.md#rumi-judge)**

Nightbench checks whether a recording preserves the evidence needed to judge an attempt. Look for a clear view of the object after release, a long enough view to see it settle, and timestamps that match the action. If the recording cannot establish where the object ended up, mark the outcome uncertain. Rumi Judge studies these calls against independent measurements in simulation, with bench tests planned. [Try the three placement examples](https://rumirobotics.com/primer/#did-it-work).

**December 29 · [Coffee lid study](https://github.com/H-Brian/rumi-research/tree/b1c3733edce4816aba58ffe8854e4bb39cec0e8b/studies/coffee-lid)**

A one-second wait and a six-second withdrawal produced the same tilt decisions on 11 simulated layouts. Neither lid check could establish whether a pod was inside. Preserve images after release and before closure. Keep the outcome unknown if the pod can move unseen. [Compare the views](https://rumirobotics.com/coffee-lid/)

**December 29 · [Observation age pilot](https://rumirobotics.com/clock-check/)**. In Rumi’s moving-target simulation, 200 ms old observations cut the count of successful placements from 34 to 11 of 50. [Replay the timing control](https://github.com/H-Brian/rumi-research/tree/main/studies/observation-age). The next research question is whether video can distinguish a command to open from the moment the object actually leaves the gripper. Record frame times, command times, and observation gaps separately. Flag unresolved cases. No new release detector is part of Nightbench yet.

When a program reports success, did the object end up in the right place and stay there? Rumi’s [agentic robotics program](https://rumirobotics.com/research/agentic-robotics/) proposes to compare an AI-written routine, one revision, and a hand-written controller on the same unseen starts in MuJoCo. Separate records of lift, position, and contact would show whether the cube stayed on the shelf. Cases with insufficient evidence would remain unknown.

Nightbench checks the recordings that a reviewer might rely on. A clean recording alone cannot verify task success. The proposed [study plan](https://github.com/H-Brian/rumi-research/tree/main/programs/agentic-robotics) belongs to Rumi Research. The diagnostic and Inspect do not run agent code or certify robot behavior.

### Related studies

**December 29 · [Camera clearance (NB-018)](evidence/camera-clearance/README.md).** The simulated marks helped screen out jams but accepted some parts with less than 2 mm to spare. The next proposed test compares them with a fixed line on 54 real webcam images, using separately measured heights and a manual fit check. This remains a [research experiment](https://github.com/H-Brian/rumi-research/tree/17916ea9cc59acabd90e84b2cc58e189b606bc84/studies/camera-clearance).

**December 27:** [GAM timing (NB-014)](evidence/gam/README.md) failed the predeclared gate across four configurations. Keep GAM research-only, not a Nightbench feature; on this fixture an ordinary RGB rule rejected 20 of 22 absent queries whereas GAM rejected none. A [follow-up on relative drop motion (NB-015)](evidence/gripper-drop/README.md) passed its episode-level gate in two Godot physics backends: 20/24 hits, 0/24 negative alerts in each. Both missed the same four falls. The [backup marker test (NB-016)](evidence/two-gripper-markers/README.md) recovered those four on replay. On fresh scenes with one marker briefly covered and a small distractor, two markers caught 32/32 falls per backend. With two similar objects the detector marked all 64 trials unknown. Next compare independently timed recordings, including look-alikes and controlled lowering. [Original GAM study](https://github.com/H-Brian/rumi-research/tree/d44ffde39a895358dae1e3e6d3c5270c9859e60c/studies/gam-robot-timing) · [Two-marker study](https://github.com/H-Brian/rumi-research/tree/953d44dac7c69fb1207bc27b8c66e2be2acc7f26/studies/two-gripper-markers).

**December 25:** The [completion audit](https://github.com/H-Brian/rumi-research/tree/809bc8b5d75a43cfa059f644bb23d70e80d2a0ff/studies/completion-audit) compared direct geometric criteria, release, and later outcome evidence. Keep this as a research-only, revocable review status until independent recordings validate object identity, release quality, and stable completion. The [evidence registry](evidence/README.md#can-we-trust-a-completion-signal) includes narrow pinned observations, not a new automatic stop feature.

[Earlier studies](STUDIES.md) · [Archived experiments](experiments/) · [Field Notes](FIELD_NOTES.md)

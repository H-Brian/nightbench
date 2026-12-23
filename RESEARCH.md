# Rumi Robotics research agenda

[Rumi Robotics](https://rumirobotics.com/) is an independent robotics research lab. We use [Nightbench](README.md) to make our checks repeatable. Our focus is independent testing for builders of affordable robots. We ask whether the evidence behind a reported success is good enough to choose a model, keep a demonstration or stop an attempt.

## Current priorities · 22 December 2026

1. **Separate changes in physics from changes in scoring.** Score the same attempts under multiple rules, then hold each rule fixed across engines. Our [128 paired drops](experiments/bin_checks/) produced seven cross-engine disagreements under one rule and zero under another at 480 Hz. Report tolerances and paired cases before recommending a simulator.
2. **Test a builder’s success detector.** Next, freeze a public LeRobot checkpoint, camera mapping, threshold and sampling rate. Use continuous recordings with independently verified successes, failed pickups, hovering and near misses. Check observation alignment and training overlap first. If evidence is ambiguous, mark it unresolved and publish the gap.
3. **Measure premature stops separately.** Compare first trigger, six consecutive samples at 60 Hz or an equivalent time window, and final score. Report false stops on failures, triggers before verified completion, missed completions and delay. Keep automatic stops disabled during collection. Use matched physical SO-101 examples as available.
4. **Keep checking data provenance.** Continue recording continuity, leakage, camera alignment and export checks when they affect a training or evaluation decision. Maintain Inspect and contribute small upstream fixes.

Before each sprint, check this list and the [reuse audit](experiments/bin_checks/AUDIT.md). Reuse public tasks and existing tools. Defer generic simulator rankings, new simulation infrastructure and broad reward leaderboards. Expand only if paired evidence changes a decision beyond a simple control. If errors disappear at realistic tolerances, document that result before pursuing a bug. The longer-term proposals below remain a backlog. The following track runs alongside the core work.

## Emerging Technology Experiments

Rumi Robotics explores ideas from outside robotics. Nightbench is the open-source toolkit where repeatable checks can become useful to other builders. A promising experiment can start without a planned product feature.

Across several sprints, aim for roughly 50% core verification and evaluation, 30% emerging technology experiments and 20% independent investigations, upstream contributions and unexpected findings. Adjust the mix when a release creates a timely opportunity.

1. Scout new work in video, small models, AI agents, mathematics, automated reasoning, software testing and memory compression. Ask what a low-cost robot builder could do differently.
2. Check prior robotics applications, code, weights, license and compute. Credit the original method and describe the adaptation.
3. Prefer a one- or two-evening pilot. Define an independent outcome, simple baseline, cost and reason to stop before running it.
4. Record informative failures and limits. Promote a check into Nightbench when others can repeat it and it changes a practical decision.

**Completed pilot · [Choosing moments for video review](experiments/frame_budget/).** A TimeTD-inspired novelty proxy helped at some budgets. Keep uniform sampling as a control, report large timing gaps alongside averages and use complete recordings. [GAM preparation](experiments/event_timing/) found that 40 of 44 successful bowl attempts already had a positive cue at the start of the final four seconds. GAM inference remains pending.

**Training follow-up · [Can two frames teach a push?](experiments/demo_budget/)** Randomly keeping 5% of synthetic marker observations beat the full-data baseline in two batches. Test stronger baselines and real camera features before recommending data deletion.

**Compression update · [SO-101 follow-up](experiments/compress_pick/).** Extreme random thinning was sensitive to which commands survived. Use one-in-four spacing as a comparison for future camera policies. Keep original demonstrations and distinguish offline command prediction from actual pickup success.

**ACT follow-up · [Training budgets](experiments/act_budget/).** At equal optimizer steps, reducing starts gave little time benefit. Keep a read-only command coverage check experimental. Defer destructive compression and test full-resolution camera policies against early stopping before promoting a feature.

### First candidate · When did the gripper let go?

Assess [GAM (Ground Any Moment)](https://arxiv.org/abs/2612.09057) alongside the LeRobot detector study. Confirm usable weights and feasible inference first. On the same continuous recordings, compare predicted grasp, release and stable placement times with independent annotations and a simple object-motion baseline. Include attempts with no release or no successful placement. Report timing error, missed events, false detections and compute cost. A model that sees future frames can help review recordings. Test with frames available so far before making any claim about live stopping. If access, labels or compute prevent a fair test, document the gap and move on.

[Research on the web](https://rumirobotics.com/research/) · [Search the Lab Journal](https://rumirobotics.com/library/) · [Browse the experiments](experiments/)

## Active research

### Data and observation verification across frameworks

**Can we establish which picture, command and recording belong together before training or accepting an agent's claim of success?** This is a narrow, practical direction for the lab, connecting our recording checks and robot-agent verification. It does not replace models, training or physical safety systems.

[Camera read checks](experiments/camera_reads/) located 2,498 failed requests in four episodes and 911 readable requests in two neighbors. Our [earlier proposal](experiments/upstream_data_verification/) passed 28 synthetic failure cases and 44 controls, yet it rejected 550 deliberate overlaps. We [withdrew the blanket rule](https://github.com/huggingface/lerobot/pull/4989#issuecomment-7937652957) and kept the regression cases. A verified export also retained 575 recorded commands and both decoded images exactly across three previously unexportable public episodes after one lossless retry. In the unrelated Robo-JEPA loader, an interior dropped image yielded 275/300 wrong sampled wrist-image/command pairs and swapping two images yielded 22/300; a tail-drop control yielded zero in sampled windows. These are deliberately generated synthetic cases, not prevalence or task-success estimates.

[Review timing](experiments/review_timing/) showed that an operator resetting a scene can make a successful placement look like a failure. Two pictures four seconds apart matched a denser check on all 67 attempts. Requiring a small vision model to agree with the color check hid both known label errors. These results support showing people the relevant pictures for review. Inspect still leaves outcome decisions to the builder.

[Testing what an image tag preserves](experiments/concept_tags/) gave us a reason to keep the pictures. Two pen pickups with opposite outcomes shared exactly the same tags at both levels of image detail we tried. Next, keep the decision rule fixed and change the object, background or camera. Measure both failed pickups accepted and good examples discarded.

[Comparing two stopping points](experiments/review_endpoints/) revealed a different problem. In 67 of 100 public Mulligan attempts the recording contained valid readings beyond the reviewed stop. Including them changed six gripper flags in marker insertion and none in nut placement. We [proposed a check upstream](https://github.com/ankile/mulligan/pull/1) for exports that lack the original results file.

**Next steps**

- Test on another lab’s recordings with a separate marker for when a person starts resetting the scene. Decide which pictures to use before seeing the outcomes. Compare AI judgments against a simple sensor check and count both missed successes and accepted failures. Keep the final decision with the reviewer.
- Hold the timing rule fixed on another setup. Include attempts where the robot briefly gets the object into place and then drops it. Compare false alarms with missed failures at the same review workload. Keep it experimental if temporary success can conceal failure.

1. Seek independent reproduction of the reported camera ranges. Check whether builders can keep unaffected views and verify a working batch. For mislabeled tasks, compare a small local vision model against a simple movement check and the publisher’s mapping. Count wrong warnings on unchanged examples.
2. Investigate opt-in verified export with real datasets and existing editing tools. Preserve source files; separate decoded readback from actual physical synchronization. Do not silently repair or relabel.
3. Check Robo-JEPA and other converted formats on pinned compatible real examples. Document legitimate T versus T+1 state/action lengths, compare existing linters and synchronization tools, and use counterexamples such as image swaps and safe tail truncation. Report exclusions and false alerts; only build an adapter if it changes a builder's decision.
4. Connect observation provenance (which camera, recording and timestamp) to deterministic outcome checks for robot agents. Compare simple baselines and return unknown when evidence is missing; no claim of a universal safety gate. Investigate OpenRUA and other existing robot-agent frameworks after checking what they already provide.

Small local AI models, simulator reliability and independent bug investigations remain open research directions. Prioritize reproducible software evidence and useful upstream contributions over new standalone products. Stop or pivot if existing checks suffice or realistic failures are not established.

### Robot learning and evaluation

**Which examples help an arm learn, and how can a builder tell whether it improved?**

In [49 successful SO-101 recordings](experiments/training_targets/), a model could learn human corrections even when the first command in each training example came from software. Excluding later corrections changed prediction error little in the matched output-layer test and more when we concentrated on handoffs. We measured how closely the model predicted commands. We did not run the pen policy on a robot.

In a [separate SO-101 cube simulation](experiments/pickup_handoffs/), we tested whether students could finish a pickup alone. Keeping corrections from a second program just before the grasp yielded 406 sustained pickups in 512 matched starts, compared with 364 when we ignored those commands. With an earlier switch the difference was only five pickups. On fresh starts, restoring whole grasp examples skipped by an early handoff rule added 22 pickups in 512. The simulation supplied the cube position directly.

Next, test whether the result survives when the robot must locate the object from images. Hold the task and test starts fixed, score unassisted pickups and track both gains and losses. Keep the recording check read-only.

In a [simulated pickup study](experiments/so101-next/), four evenly spaced demonstrations came within 0.1 percentage point of four chosen by a planner. The controller already knew the cube’s coordinates. We would repeat the comparison with a camera model that has to locate the cube, using equal training budgets and the same unseen starting positions.

[Changing the camera order](experiments/camera_routing/) also showed why we separate command predictions from completed tasks. A model’s prediction error rose sharply on recorded eraser movements. In a different model and task, each camera order produced one simulated cube lift in five starts. Those five starts leave the effect on pickup success unresolved.

In a [follow-up on unused camera inputs](experiments/camera_slots/), supplying a black picture changed the first shoulder target by a median 25.4° across 12 starts. In 20 separate simulated starts, the arm held the cube up 7 times with two images and 0 times with black added. On a second release, the command change exceeded a fresh random draw in 9 of 10 recorded windows. We have no task outcomes for that model. We are keeping this as a reproducible comparison until we have evidence that builders need a separate tool.

A smaller change gave a different result. When we [advanced one camera by one frame](experiments/camera_slots/LAG.md), arm prediction error increased in five of ten windows and decreased in five. We keep the [recording check](experiments/inspect_comparison/) separate from claims about model performance. The next practical test is whether a builder can use [Inspect](INSPECT.md) to identify a specific recording problem and decide what to do about it.

### Simulation and reality

**Which results survive a change in simulator or scoring rule?**

MuJoCo and Bullet disagreed on [35 of 256 simulated pushes](https://rumirobotics.com/#sim) when a hit meant finishing within 20 mm of the target. Changing the cutoff changes which pushes count. Neither simulator tells us on its own what a physical arm will do.

We haven’t run our own hardware trials. A future comparison could test a selection of cases where the simulators disagree alongside matched cases where they agree. We would report the final distances as well as the hit rates.

### Robot agent verification

**When can independently checked evidence support a robot agent's claim that it finished a task?**

Our [eight connected investigations](experiments/robot_agent_verification/) include a new analysis of published EmbodiedBench simulated traces: 1,217 of 1,578 all-positive command sequences ended in task failure. In 680 separately staged MuJoCo renders, an explicit fixed-target and freshness check cut false confirmations from 85 to 43 but raised unknowns from 46 to 246. These are artificial stress cases, not physical tests or field error rates. We also found that simple checks sometimes match complex ones and that re-timestamped images or jointly moving references can defeat deterministic checks.

**Next:** examine observation provenance in existing camera adapters before adding a new gate. Use supported / contradicted / unknown outcomes with a declared scope. No LLM-judge comparison or hardware safety certification. Keep other programs and Field Notes active.

### Agent-assisted model specialization and independent evaluation — exploratory

[Google Model Specializer](https://arxiv.org/abs/2612.25603) motivates a workflow for choosing a model and tuning strategy, checking the data, comparing simpler controls and auditing outcomes rather than trusting the agent's conclusion. We apply the methodology independently, not Google's implementation. Related robotics systems include [Berkeley Agentic Robotics Toolkit](https://github.com/BerkeleyAutomation/Berkeley-Agentic-Robotics-Toolkit), [Robo-COP](https://arxiv.org/abs/2610.09228), [SayCan](https://say-can.github.io/) and [RoboGen](https://proceedings.mlr.press/v235/wang24cc.html). We are not proposing another general training platform.

[First CPU pilot](experiments/model_specializer/): SmolLM2-135M selected the requested fixed skill on 16/64 synthetic held-out instructions; dev-selected prompting scored 11/64, a fitted frozen-base head 22/64 and partial fine-tuning 15/64. A traditional text classifier scored 43/64 and a rule-plus-model hybrid 42/64; the text classifier failed every indirect request. A selective rule completed 32/32 attempted tasks and abstained on 32. The 320 actual MuJoCo trials shared a coordinate-aware pusher, not an SO-101 or camera policy. On all ordinary scenes, even a wrongly selected skill could succeed on its own terms. The reference labels know the actual requested goal.

**Next:** use independent instructions, a stronger local model, a compositional parser and goal clarification, with a separate development set and untouched final test. Score intended task completion, wrongly selected skills, abstention, latency, and budget separately. Expand to camera-based feedback only once the language interface is reliable. Keep data/observation verification and upstream regression work as the near-term priority. Stop if simple existing approaches suffice.

## Ongoing Field Notes

[Field Notes](FIELD_NOTES.md) cover specific software problems wherever we find them. Our first two trace a dropped picture through a training batch and check how rounding makes a still sensor appear to move. Each links to earlier work and reproducible tests. Our [video merge study](experiments/merge_intervals/) distinguishes read errors, wrong returned pictures and edits that fail even when commands load. We are investigating offline comparisons with original recordings as an optional Inspect feature. We also have an [external replication of the dropped-picture case](https://github.com/huggingface/lerobot/pull/4989#issuecomment-7902006929).

## Exploratory questions

These are ideas for future tests. The links give background on what prompted each question.

- **Small local models.** On one computer, can a compact model that receives [fresh images more often](https://rumirobotics.com/primer/#local) beat a larger model using older images? Compare pickups, response time and memory use.
- **Embodied intelligence.** If we [change the words](https://rumirobotics.com/primer/#views) and hold the scene fixed, will the arm pick the requested object? Swap the objects’ positions to test whether the arm simply favors one spot.
- **Autonomous improvement.** Can an arm use a previous miss to do better on a new attempt? Our [timing experiment](experiments/visual_timing/) used a fixed rule and tested no learning from mistakes.
- **Alternative architectures.** When can a small language model [selecting from a set of movement skills](https://rumirobotics.com/primer/#pretrained) match a model that predicts commands directly? Include a simple keyword rule for comparison.

## Beyond LeRobot: exploratory cross-ecosystem agenda

*Landscape review, December 21, 2026. Proposed investigations, not completed Nightbench experiments or validated product gaps.*

Better robot AI does not eliminate the need to test the software around it. A policy (a model or program that chooses a robot's actions) can produce a perfectly sensible command that is misinterpreted by an adapter, controller or simulator. Likewise, an AI-written skill can report completion without accomplishing its task. The same independent testing approach that we use for recordings can investigate these boundaries. Our initial focus remains affordable robots, public artifacts and CPU-friendly, reproducible checks. We are not committing to a new standalone product or replacing our existing Inspect work.

### 1. Robot-command compatibility

**Question:** Does the command the model intended retain its meaning all the way to the robot? Joint ordering, angles in degrees versus radians, relative versus absolute movement, gripper direction and coordinate frames can all cause valid-looking commands to behave incorrectly.

- [OpenPI](https://github.com/Physical-Intelligence/openpi) / [ALOHA issue #606](https://github.com/Physical-Intelligence/openpi/issues/606): historical discussion of the ordering of joint and gripper inputs.
- [OpenPI issue #899](https://github.com/Physical-Intelligence/openpi/issues/899): a closed report of dimension and unit compatibility problems with a Pi0/LeIsaac/SO-100 integration. The reported symptoms and suggested causes are leads, not our own confirmed diagnosis.
- [OpenVLA](https://github.com/openvla/openvla), [Octo](https://github.com/octo-models/octo), and [Open X-Embodiment](https://github.com/google-deepmind/open_x_embodiment): meaningful differences in action representations, data conventions and conversions are worth examining.
- Existing infrastructure overlaps substantially: [Policy Space](https://github.com/X-Square-Robot/policy-space) defines interfaces for observations, actions and evaluation; [XPolicyLab](https://github.com/XPolicyLab/XPolicyLab) integrates policies with common deployment and evaluation interfaces; [RoboPolicy Gateway](https://github.com/browingkourtsr122-oss/robopolicy-gateway) provides command checks and replay. We should use or contribute to existing interfaces rather than build another generic gateway.

**First test:** Select two accessible adapters, pin their revisions and compare historical problem cases with current and clean configurations. Exercise the actual conversion code with known joint, gripper and coordinate commands. Use a documented reference or an independently computed expected result, not merely round-tripping through the same implementation. Compare against ordinary schema, dimension and range validation; record the exact affected fields, intended and interpreted values and false alarms. Use simulation or mock controllers only. If the existing checks already catch the problem, prefer a regression test or upstream contribution to another tool.

### 2. AI-generated robot skills and small models — longer-term opportunity

**Question:** Can a robot-control program written by an AI agent be treated like software that has tests, rather than relying on a successful demo or the agent's own claim that it finished?

[OpenRUA](https://github.com/terminalworld/OpenRUA) connects coding agents to native ROS 2 interfaces and records benchmark runs, transcripts and workspaces. [Kinex](https://arxiv.org/abs/2612.12448) explores reusable AI-generated skills and programs that can execute without further language-model calls. Both are relevant prior work, not evidence that the proposed Nightbench checks are unique.

Start with accessible, frozen programs or public examples. In simulation, vary starting poses, object positions, stale observations, missed grasps and interrupted commands. Measure verified task completion, false completion claims, recovery attempts and resource use. Include unmodified controls, simple scripted or keyword baselines and held-out variations. Later, compare small local models against larger ones under the same task and timing budget. Credit existing benchmarks and recovery tests; do not create a new benchmark unless a practical gap remains. No hardware or fresh large-model experiment is required to begin investigating frozen code.

### 2a. Deterministic controls for robot agents

**Question:** Can an independent rule engine stop an agent from executing the wrong sequence of otherwise permissible robot actions, without blocking useful behavior or relying on another language model to judge every decision?

This is inspired by [AWS Greenlight for Agents](https://docs.aws.amazon.com/greenlight/latest/userguide/what-is-greenlight.html), which checks policies and enforces approved tool-call rules outside the model. The analogy is task-level control, not a claim that enterprise authorization alone can guarantee safety in physical environments. Consider an agent asked to sort a cube: a permitted gripper command and a permitted lift command can still be wrong in sequence, when an observation is stale, or when a grasp has not been verified. A reported successful action is not proof that the cube was moved.

There is close prior work. [RoboGuard](https://github.com/KumarRobotics/RoboGuard) combines language-model grounding with formal specifications and plan synthesis; [SafeGate](https://arxiv.org/abs/2604.05427) proposes deterministic execution gates and task safety contracts; [ROSMonitoring](https://autonomy-and-verification.github.io/tools/ros-mon) checks robot software at runtime; [SafeOrchestrate](https://arxiv.org/abs/2611.09364) applies runtime constraints to agent-directed physical systems. Existing projects including [ros2_control](https://control.ros.org/) and the command-interface tools above already enforce various motion bounds and validate commands. The proposed niche is a small, offline-testable task-level checker for affordable robot builders, ideally a contribution or plugin to existing software rather than a new controller. Whether it is needed has not yet been established.

#### Backlog for robot-agent controls

**Scope:** One private, CPU-first experimental sprint; no physical actuation, model training, paid APIs or requirement to deploy a new product. The deliverable is evidence and runnable tests, not a safety certification.

1. **Investigate actual interfaces and prior work.** Inspect pinned source, runnable examples, tests and issue threads for SafeGate, RoboGuard, ROSMonitoring, OpenRUA and existing command-validation tooling. Look for an accessible public manipulation trace or skill with observable task events. If the relevant interface already implements equivalent checks, reproduce its behavior and look for a specific missing regression instead.
2. **Define the task and independent reference.** Use a tabletop pick-and-place task with a clearly stated goal. Specify what is observable and what remains unknown. Predefine allowed transitions (observe, request grasp, establish grasp evidence, move, release at target, confirm placement), freshness and session identity requirements, and a bounded retry policy. Obtain evidence from simulated state or a trusted test harness, not the agent's own declaration. Keep exact rules and reference labels separate from the checker's implementation. Include legitimate alternate action orders and recovery paths.
3. **Build a small offline prototype.** Feed typed commands and timestamped state/events to a local rule engine. Return allow, block or unknown with the exact rule and explanation; do not forward commands to hardware. Maintain session-specific history and invalidate stale or missing evidence. Test ordinary valid actions, same-action/different-history pairs, duplicated or out-of-order events, failed grasps, unsupported commands, resets and stale observations. First use actual public examples where available; deliberately constructed fixtures must be labeled synthetic, not presented as observed failures.
4. **Run controlled comparisons.** Replay identical traces through an unchecked baseline, a simple schema/range/freshness checker, and the stateful rule engine. If a suitable locally runnable language model is already available, add a repeatable LLM-judge baseline and a hybrid with deterministic final enforcement. Otherwise explicitly defer these arms, rather than simulate their results. Use identical evidence, separate rule-development cases from held-out cases, include clean and ambiguous controls, and report both missed violations and false blocks (and unknowns separately). Measure decision latency locally. When possible, test whether a real adapter alters the meaning of an already-permitted command; enforcement must cover the command actually delivered.
5. **Test sequences, then consequences.** Exhaustively enumerate a small finite state model or use an available solver such as [Z3](https://github.com/Z3Prover/z3) to find whether any modeled permitted sequence violates the declared rules; state the bounds, assumptions and counterexamples. If a compatible CPU simulator and task are usable, run paired starts with the unchanged controller and the guarded version, scoring actual object placement, retries, unnecessary denials and recovery. Otherwise stop at offline trace verification and label that limit. Blocking an action is not equivalent to completing the task.
6. **Decide whether to keep, contribute or stop.** Before turning this into a tool, require evidence of a practical gap not already addressed by the closest working baseline. A useful first milestone is catching a documented or faithfully reproduced sequence-level mistake missed by simple per-command validation, while retaining all agreed clean controls in the held-out test. Report the denominator, limitations and any counterexamples; a result on synthetic fixtures alone only warrants a proof of concept. If existing software already covers it, prefer a reproducible regression or integration. If it fails or adds too many false blocks, report the null result and return to the other investigations.

**Outputs:** A concise plain-English experiment README, pinned sources and dependencies, runnable code, automated tests, derived metrics and a short keep/pivot/stop decision. Track offline rule enforcement, simulated task success and real robot safety as different outcomes. Do not claim that a deterministic decision, bounded proof or simulation establishes physical safety. Sensor correctness, concurrency, actuator behavior and bypass-resistant integration remain distinct concerns. Keep the broader research agenda and existing Nightbench tools intact.

### 3. Simulation reproducibility

**Question:** Can we reproduce a successful demonstration by executing its commands, rather than simply resetting the robot to each recorded position?

[ManiSkill issue #1372](https://github.com/mani-skill/ManiSkill/issues/1372) documents action-replay divergence on a dynamic task; a maintainer explains why state replay can avoid accumulated simulation differences. [robomimic](https://github.com/ARISE-Initiative/robomimic) already supports playback of demonstrations. Compare these modes on existing public artifacts, keeping the task, starting state and controller fixed. Measure first divergence, end-effector deviation, object motion and final task score. Check relevant simulator and dependency versions. A prettier replay is not necessarily evidence of a reproducible policy; discrepancies also need not imply a simulator bug.

### 4. Virtual robot model verification

**Question:** Do two published descriptions of the same robot actually specify equivalent motion and constraints?

[Source Robotics](https://github.com/Source-Robotics/robot_descriptions) provides URDF and MuJoCo descriptions of desktop robot arms including PAROL6. Start with PAROL6 and SO-101 where compatible descriptions are available. Compare named joint positions, end-effector transforms, gripper motion and limits, collision geometry and relevant actuator parameters. Account for intended differences in configurations and conventions. [urdf2any](https://github.com/syundo0730/urdf2any) already converts formats and checks parity with reference importers. Build on that work; any future registry should record tested configurations and revisions, not claim that virtual equivalence proves real-robot accuracy.

### 5. Field investigations beyond one ecosystem

[MoveIt 2 issue #3778](https://github.com/moveit/moveit2/issues/3778) reports commanded acceleration exceeding configured limits by as much as 2.75 times in a mock-hardware setup. This is a candidate for independent reproduction and checking which limits apply at each interface, not a verified Nightbench result. ROS 2 data timing and synchronization also deserve attention where specific reports warrant it, but [rosbag-doctor](https://github.com/sylvesterkaczmarek/rosbag-doctor) already offers recording diagnostics.

Look for documented, consequential reports, reproduce the smallest useful case, compare old and fixed revisions, test clean counterexamples and contribute regression evidence to existing projects when it improves their work. Avoid asserting hardware safety from software-only tests.

### Priorities and decision rules

| Direction | Feasibility at home | Qualitative potential |
|---|---|---|
| Command semantics and adapter compatibility | High | Very high |
| AI-written skills and regression tests | Medium–high | Very high |
| Deterministic robot-agent task controls | High for offline checks | Very high (hypothesis) |
| Simulation replay and reproducibility | High | High |
| Virtual robot model validation | High | High |
| Independent bug investigations | High | High |

These are working judgments, not market validation. The current priorities above govern sprint selection. The common research theme is verifying whether intentions become correct actions and outcomes as robotics software changes, while leaving room for data integrity, low-cost models, simulation and unrelated field investigations. Prioritize results that change a builder's decision. Stop or pivot if existing tests suffice, realistic failures cannot be reproduced, or the proposed improvement cannot beat a simple control. Record null results too.

## How we evaluate a result

1. Pick a decision someone building a robot faces. Check existing tools, open fixes and published tests first. State which unanswered question could change the decision.
2. Identify a simple comparison. Match the inputs, starting positions, time limits and scoring rule where the setup permits it.
3. Say which part of the system we tested. A changed command, a simulated pickup and a real pickup are different measurements.
4. Link the exact versions and explain which calculations can be repeated from saved outputs. Give credit for earlier reports.
5. Record failed attempts, uncertainty and conditions where the result might change. A single useful finding can stand on its own.

Have a reproducible example? [Open an issue](https://github.com/H-Brian/nightbench/issues/new) with public inputs, the software revision and what surprised you. Please omit private data and credentials.

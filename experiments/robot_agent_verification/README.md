# Robot agent verification

**A robot can execute its commands correctly and still fail the job.** What can inexpensive, repeatable checks actually establish about an AI agent's actions? What evidence is missing?

This is a research program within [Rumi Robotics](https://rumirobotics.com/), not a new safety product or replacement for Nightbench Inspect. A deterministic check is a rule that gives the same answer for the same inputs. That does not guarantee the inputs are true, fresh, correctly calibrated, or sufficient to establish physical success.

## Results from eight connected investigations — December 21, 2026

| Study | Evidence | What we learned |
|---|---|---|
| 1. Command status and evidence scope | Mocked pinned OpenRUA helpers; abstract synthetic trials | Some command helpers can exit successfully even when the mock controller reports failure. Scoping evidence to the intended action reduced false permissions in designed stress tests but also blocked valid decisions. Not a measured deployed bug. |
| 2. Task outcomes in physics | Simplified Matter.js tabletop simulation, paired injected faults | A simple correlated target check tied the more elaborate stateful guard: 97/120 tasks completed with zero incorrect transitions in one noise setting; both had 69/120 and one incorrect transition in persistent noise. No complex rule engine justified. |
| 3. Execution vs. completion | [Fresh analysis of published EmbodiedBench simulator logs](command_status/) | 1,217 of 1,578 episodes in which every command had positive status still failed the overall task (77.1%). EmbodiedBench already distinguishes these labels; this is an independent analysis, not a benchmark bug or new robot rollout. |
| 4. Release vs. placement | robosuite, upstream #830 / #840, plus 72 staged dynamic paths | Reproduced the known held-object success issue. Requiring release/stability delayed confirmations; adding a 250 ms hold missed six eventual successes within one second. No false confirmations in the matched dynamic-path comparison. |
| 5. Gripper telemetry | Public SO-101 recordings, 87 eligible episodes, 43 stable windows | Position-minus-command alone was weaker than the simple command baseline within both selected datasets. Tiny failure samples and task labels, not independent grasp truth. |
| 6. Tactile evidence | Public SoTac recordings, 61 paired approach/transport comparisons | Either-pad force separated 121/122 phase windows versus 118/122 for a simple nonzero-taxel baseline and 107/122 for command. Phase annotations partly use tactile data; even a failed cup placement had both pads loaded. This does not prove grasp or task success. |
| 7. Camera evidence and moving targets | Public SoTac and separate policy rollout recordings | Shape/stability check supported 13/14 held-aside recordings (the remaining one unknown). On 12 failed changed-rig rollouts it falsely confirmed one, contradicted two, and abstained on nine. A post-hoc reference check turned the false confirmation into an unknown, not a validated fix. |
| 8. Evidence validity | [680 fresh staged MuJoCo rendered scenes](observation_contract/), independently repeated seed grid | For fixed planar placement, adding reference and timestamp checks reduced false confirmations from 85 to 43 but increased unknowns from 46 to 246. Renewed stale metadata and jointly displaced reference markers still fooled the check. No policy, robot dynamics, or hardware trials in this experiment. |

## Why builders should care

A model proposes an action. A controller may acknowledge the movement. An observation can support a specific result (such as an object being inside a marked region), but that observation has limits. A task may require additional evidence that the object was released, is the correct object, is supported, or that the intended reference actually stayed fixed.

Instead of asking a second AI model to approve every action, a program can check the evidence it actually has and return **supported, contradicted, or unknown**, with a reason and declared scope. Unknown is not a pass or proof of failure. These experiments do not compare against an LLM judge, prove a deterministic method superior, authorize actions, or establish physical safety.

## What is reusable now?

- [Command-status audit](command_status/): standard-library Python, pinned logs, aggregate results, independent counting script, and tests.
- [Observation contract](observation_contract/): CPU-rendered reproducible scene generator, checkers, separate seed replication, aggregate outcomes, and counterexample tests. The small receipt consumer is exploratory, read-only and accepts already produced metadata; it does not authenticate cameras or control hardware.
- [Sources from all eight studies](sources_by_study.json): source pins and related references for the research sequence. The other six rows are study summaries, not complete public reproductions; their experimental artifacts are not included in this release. No raw recordings or weights redistributed.

## Related work and decision

Task and runtime verification are established fields: [ROSMonitoring](https://autonomy-and-verification.github.io/tools/ros-mon), [BehaviorTree.CPP](https://www.behaviortree.dev/docs/guides/pre_post_conditions/), [SafeGate](https://arxiv.org/abs/2604.05427), [OpenRUA](https://github.com/terminalworld/OpenRUA), [FailBench](https://metric-ai-lab.github.io/failbench/), and [AprilTag](https://april.eecs.umich.edu/software/apriltag) all cover relevant parts. We have not benchmarked competing products head-to-head. The lab's narrower research question is how to test whether the evidence needed by an existing deterministic predicate is still valid in affordable robotics software.

**Keep the independent outcome/evidence checks. Pivot from a generic gate or success detector to observation provenance:** capture versus receipt time, clock domain, camera identity, sequence, legitimately static images, and replayed or renumbered samples. Compare existing camera-adapter freshness behavior first; retain a regression test or stop if existing tools already suffice. Continue the broader data-integrity, model, and simulator studies. No physical trials yet and no demonstrated product demand.

# Command execution versus task success
Date: 2026-12-21

## Plain English finding

A robot can execute every requested movement successfully yet fail to do the job. The public EmbodiedBench manipulation release is an unusually useful source because it stores both individual command statuses and the benchmark's separate episode-level task success. This is a **new analysis of previously released simulated trajectories**, not fresh robot trials, newly trained models, or evidence of actual physical failures.

Downloaded the multi-step JSON at the pinned revision (17,808,872 bytes, SHA256 in sources.json). Analyzed all 1,767 episodes across eight model names and five evaluation subsets, not the larger image archive or the derived single-step file. One episode was empty and excluded from command-status comparisons; it had a recorded task failure. All 1,766 nonempty episodes had sequential step IDs and known binary action statuses. There were no duplicated episode identities and no disagreement between the numeric status and standardized feedback strings in the release. These two representations are not independent sensors.

| Measure | Count |
|---|---:|
| Commands with positive execution status | 22,534 / 23,523 (95.8%) |
| Episodes with successful task outcome | 365 / 1,767 (20.7%) |
| Episodes with every command positive | 1,578 |
| Of those, task failed | 1,217 / 1,578 (77.1%) |
| Episodes with last command positive | 1,665 |
| Of those, task failed | 1,300 / 1,665 (78.1%) |
| Episodes with a failed command that nevertheless succeeded | 4 |

The 'all commands positive' baseline has 361 true-positive, 1,217 false-positive, 184 true-negative, 4 false-negative, and one unknown prediction. The 'last command positive' baseline has 365, 1,300, 101, 0, and one unknown respectively. These are comparisons against the published benchmark label; not evaluations of an implemented online gate. Every model and subset includes all-positive episodes that failed. In the base Claude episode 1, fifteen positive commands still ended with a task failure. Four released success episodes contained negative command statuses (IDs in results.json); a hard stop on any execution error would interrupt those traces, but the causal counterfactual is unknown.

## What the benchmark already does

The dataset card distinguishes success from action_success. The current inspected source makes action_success true on no exception, and task_success true when the task's termination and reward criteria are met. The task environment invokes its success predicate. The dataset feedback wording differs from current source; we have not established the exact historical commit used to generate these logs. The benchmark does NOT equate command execution with task success. This is not a bug in EmbodiedBench and should not be presented as a novel general insight. We independently cross-tabulated the release's labels to quantify the practical consequences of using one in place of the other.

ROS/BehaviorTree.CPP already supports condition and postcondition logic. The 2025 unified failure-handling paper studies reactive verification and recovery, including real manipulation; Uni Robot Agent documents native outcome separate from finish requests; OpenRUA tracks both latched and end-state success. These are overlapping design patterns. No claim of absence of competition.

## Recommendation

KEEP a small deterministic evidence interface as a research direction, PIVOT away from a broad rule engine. Separate command status, observable task predicates, and final goal status; require a task-specific observation for verified completion. Unknown must remain unknown. Do not auto-block after every negative command, do not auto-retry, and do not rely on another language model to provide a ground-truth measurement. The checker can validate metadata consistency and quantify the proxy gap, but the outcome label exists only because the simulator provides it; a camera-only hardware agent may lack such a reliable predicate.

Next feasible question: find a released agent or simulator that exposes an independent task predicate (e.g., object inside target region) and a lower-level command status, and use existing traces or a CPU simulator to test objective postconditions on paired task failures and successes. Freeze criteria, compare against built-in oracle and simpler last-command baseline; explicitly test wrong object, wrong destination, transient success, and sensor unknowns. Avoid repeating generic synthetic guard comparisons. Only pursue adapter if it adds a concrete check not already exposed and builders care.

## Reproduce

Python 3.12 standard library, no model or images. From this directory:
- python -m unittest -v
- python reproduce.py (downloads pinned JSON locally; does not upload)
- python independent_check.py local-only/eb-man_dataset_multi_step.json

Or with a verified already-downloaded source: python audit.py PATH --out results.json.
Six synthetic unit tests passed (schema/counterexample/unknown/duplicate cases), an independent recount passed, and reproduction using the same pinned local bytes produced a byte-identical results JSON. This bundle excludes raw third-party data and model weights.

Prior sprints: 01 mocked actual ROS adapter source and did not claim measured physical failures; 02 ran a simplified Matter.js tabletop simulator with injected faults and found an ideal fresh-observation baseline performed well. 03 adds genuine third-party recorded simulation evidence, not a new simulation. 

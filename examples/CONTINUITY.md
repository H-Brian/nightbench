# Can motion reconnect clips from the same recording?

**Sometimes it can suggest the next clip. We would still use the publisher’s recording IDs to build a test set.** A permissive rule recovered 35 of 50 complete mug recordings but also connected unrelated recordings in every negative trial. The stricter rule exposed in the command line protected against that mistake on the mug control. It recovered zero complete mug recordings.

## The mug recordings

The [publisher’s cut map](https://huggingface.co/datasets/IgnatiosBekis/so101-cube-into-mug-subtasks/blob/85a53d6d7f224e083d889e0bd45718c952f95ac1/meta/source_cuts.csv) describes 50 recordings of six subtasks each. The 300 clips have 250 joins in publisher order. Some touch, others have 1 to 84 missing frames, and 50 pairs share five frames. Every clip also has 50 extra copies of its last state and action. Those copies hide the overlap from an ordinary end-to-start check.

For this specific release, we can verify those extra copies and ignore them in memory. These settings were chosen after inspecting the source map.

```sh
nightbench check ./mug --method motion --trailing-hold 50 --minimum 5
```

| Extra rows ignored | Minimum identical frames | Matching pairs |
|---:|---:|---:|
| 0 | 9 | 0 |
| 0 | 5 | 0 |
| 50 | 9 | 0 |
| 50 | 5 | 50 |

All 50 matched the direction and length in the map. The video interval check found zero. This recovers the release-to-return overlap in each recording, leaving the other four joins unresolved. These exact matches establish that some motion rows repeat. They cannot tell us which data a model trained on.

Use this option only when the padding convention is known. The checker rejects a mismatched hold in any episode. A real pause can also produce repeated rows. Shorter matches increase the risk of coincidences. The default check still keeps every row and requires nine matching frames for motion.

## Review possible neighbors

```sh
nightbench continuity ./mug
nightbench continuity ./mug --split split.json
```

Supply a LeRobot folder with `meta/info.json` and complete numeric Parquet files in `data/`. Use consistent units, channel order, and sampling rates. The [split file](../TOOLS.md#check-a-split) is optional. Each candidate gives a proposed before and after clip, the normalized state distance, and the distance to the nearest competing match, if available. A smaller distance indicates a more similar pose. It is not a probability.

With a split, inspect `crossing_candidates` against video or recording logs. This list contains direct pairs only. The command returns 0 on completion and 2 on input errors. It never proposes a new split or triggers an overlap failure.

### What the comparison measures

We reassigned episode numbers at random and withheld task names, video references, timestamps, recording IDs, and the expected group count from the matcher. Scoring then compared each proposed direction against adjacent clips in the publisher map. A recording counts as intact only if one connected group contains exactly its clips.

| Mug result | Endpoint baseline | Stricter command |
|---|---:|---:|
| Touching cuts found | 131 / 131 | 106 / 131 |
| Cuts with a gap found | 54 / 69 | 0 / 69 |
| Short overlaps linked | 48 / 50 | 18 / 50 |
| Correct joins | 233 / 250 | 124 / 250 |
| Wrong joins on the full set | 0 | 0 |
| Complete recordings recovered | 35 / 50 | 0 / 50 |
| Trials with false links when no true joins exist | 300 / 300 | 0 / 300 |

**Why the last row changes the interpretation.** Each trial kept one random subtask per recording. Every possible join was wrong by construction. The baseline proposed 2,876 links in 300 trials. A plausible endpoint becomes misleading when the true neighbor is missing. Trials reused recordings across three random seeds. Testing only the first or only the last clip would miss this risk.

The modified exact check and the continuity experiment examine some of the same pairs. Do not add their totals together.

### Other recordings and stress tests

On two related public pick/place sets the stricter rule recovered 12 of 12 and 10 of 12 publisher joins. On the combined Isaac pick and place releases it recovered 32 of 50. It added no incorrect links on those complete sets. These and the mug results are development measurements.

We also cut episodes of at least 80 frames in half. In one run the two halves touch. In another we remove the first three frames of the second half. Finally we give the matcher the original uncut episodes. We treat distinct original episode IDs as unrelated for these controls. The publisher may have recorded several episodes back to back, so these results measure errors against the constructed test labels.

| Dataset | Cuts | Touching, correct / wrong | Three missing frames, correct / wrong | Links on uncut inputs |
|---|---:|---:|---:|---:|
| Simulated lift | 258 | 251 / 0 | 80 / 5 | 0 |
| RoboCred box | 50 | 47 / 0 | 9 / 0 | 0 |
| RebelDot cubes | 250 | 236 / 0 | 34 / 0 | 0 |
| Towa25 v1 | 400 | 363 / 0 | 4 / 0 | 0 |
| LeRobot blue cube | 200 | 196 / 1 | 117 / 0 | 0 |
| Cache-SCA stacking | 100 | 88 / 12 | 21 / 20 | 11 |
| IlyaGusev gum | 155 | 134 / 5 | 20 / 5 | 5 |

We inspected the first four controls while developing the rules. We ran the last three after choosing the filters. On those three sets the matcher found 418 of 455 planted touching joins and added 18 wrong ones. With three missing frames it found only 158 of 455 and added 25 wrong ones. That sensitivity is why the experimental command is separate from the split checker.

### How the matcher works

1. Count extra identical state and action rows at the end of each clip. Estimate the common hold from the lower tenth percentile, treating values under five as zero. Discount up to that many repeated rows in each clip.
2. Scale each joint by its standard deviation over all original frames. Match an end to a different clip’s start only when each is the other’s unique nearest candidate in Euclidean distance. Require state changes within the five frames on each side and a distance at most twice the 99th percentile of within-clip state steps. This is the endpoint baseline.
3. The stricter rule also requires command changes within each window. Compare the step across the join and the two changes in step around it with movement inside the clips. For each order of difference, scale each state and command channel by its own standard deviation, with a floor of one millionth. Reject a join if any of these vector lengths exceeds the corresponding within-clip 99th percentile.

The method keeps numeric trajectories in memory and compares all endpoints, so doubling the number of clips roughly quadruples distance comparisons. It can miss stationary boundaries and mistake a shared reset pose for a join. The thresholds reflect these development data. They have no general error guarantee.

## Reproduce

Install the checkout with `python -m pip install .`. The first command downloads roughly 2.3 MB. The second uses about 53 MB total. No videos or model weights are needed. Use the same optional cache directory to reuse verified files.

```sh
python examples/verify_continuity.py
python examples/verify_continuity.py --controls
```

[Input revisions and digests](continuity.json) · [Saved results](continuity-results.json) · [Matched prediction test](MUG_ERROR.md) · [Survey](SURVEY.md) · [Back to Nightbench](../README.md)

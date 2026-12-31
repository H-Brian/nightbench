# How often did Nightbench find overlap?

The December 18, 2026 screen found **one pair of related simulation releases with identical movements**. All 249 matches came from the [Towa25 v1 and v2 example](../MIX.md#try-the-real-examples) already used in development. We found no additional positive pairs. The screen gives little evidence that accidental leakage is widespread. It also cannot show how often anyone trained on a test set.

| Question | Completed checks | Hits |
|---|---:|---:|
| Do two episodes refer to overlapping frames of the same camera file within a dataset? | 48 datasets, 92,640 episodes | 0 datasets |
| Do two datasets share a complete sequence of joint positions and commands? | 26 datasets, 325 possible pairs | 1 pair involving 2 datasets |
| Do matches cross Hugging Face account or organization names? | 308 pairs, including 259 with the same frame rate and vector widths | 0 pairs |

Mix read 26,559 episodes and excluded one because a motion stream was constant. It compares whole float32 sequences with the same shape. Sharing a movement does not establish that images, instructions, or rewards match. It can be intentional. A shared account name is only a rough indicator of a relationship between releases.

## What made it into the screen?

We froze the top 200 results by download count for each Hub search, [so101](https://huggingface.co/api/datasets?search=so101&sort=downloads&direction=-1&limit=200&full=true) and [so100](https://huggingface.co/api/datasets?search=so100&sort=downloads&direction=-1&limit=200&full=true). Rankings can change. A search hit alone does not verify which robot was used.

- Of 400 distinct results, three were unavailable or restricted. Another 269 lacked the required root layout with both `meta/info.json` and episode Parquet files under `meta/episodes/`. This excludes older formats even when Mix could read them.
- Of 128 LeRobot v3.0 layouts, 85 listed at least 100 episodes. To bound download cost, each check allowed up to eight Parquet files totaling at most 75 MB per dataset. The limit applied separately to episode metadata and motion data.
- For video intervals, 36 exceeded the budget and one had mixed camera frame rates. For Mix, 59 exceeded the budget. Only one dataset from the SO-100 query qualified for either final sample.

The results favor popular releases with few files. The samples include simulations and multiple versions from the same publishers. They exclude the 600-clip sorting example. Cleanly cut clips and changes in numeric precision can escape these checks. The checks use different denominators and cannot be added together.

## Reproduce the counts

After installing Nightbench, run the following from the repository root. Allow about 690 MB of downloads and temporary disk space. No video files are downloaded.

```sh
python examples/verify_survey.py
```

Compare the output with [the saved counts](survey-results.json). The [manifest](survey.json) records search ranks, revisions, exclusions, sizes, and SHA-256 digests for the 251 inputs. For example, `so101-070` is result 70 from the SO-101 query. The verifier replays the frozen sample using Nightbench’s video checker and Mix fingerprinting code. It stops on missing or changed inputs. The original search ranking and exclusions recorded before download are fixed in the manifest.

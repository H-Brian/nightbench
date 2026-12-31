# RoboFAC text extraction for the concept comparison

Use Python 3.12 with the standard library. Keep the text and source cache local. Only the scripts, hash manifest, this note, and the aggregate results belong in a release.

```sh
python prepare_robofac.py --cache robofac_source --out raw/records.jsonl
python -m unittest test_robofac
```

## What an example measures

The [RoboFAC dataset](https://huggingface.co/datasets/MINT-SJTU/RoboFAC-dataset/tree/d18353ab36db82ff888ebc9e8485c9fa77e1b25b) by MINT-SJTU is pinned at revision `d18353ab36db82ff888ebc9e8485c9fa77e1b25b`. The 47 evaluation annotation files have their SHA-256 digests listed in `robofac_sha256.json`. No video or model weights are downloaded by these scripts.

The input is the assistant’s answer to the open-ended failure explanation question. The target is the separately supplied failure identification answer from the same clip. Neither prompts, multiple-choice options, file paths, nor task names are needed as classifier inputs. [Ye et al., version 4, section 3](https://arxiv.org/html/2505.12224v4) describe extracting identification labels from source descriptions and using GPT-4o with that description and video to generate the explanations. These are related annotations. This checks recovery of a label from generated prose. It does not establish visual failure detection or how a model would handle spontaneous reports from builders.

| Source | Video records | Paired labels and explanations | After grouping | Literal label present |
|---|---:|---:|---:|---:|
| Real SO-100 recordings, six tasks | 1,204 | 960 | 480 | 153 |
| Simulated trajectories, all classes | 6,720 | 210 | 210 | 85 |
| Simulated subset with the three real-world classes | — | 161 | 161 | 66 |

The SO-100 camera views above and right-front give exactly the same text and label for each attempt. We collapse by task path and episode, selecting the lexicographically first path. Every remaining explanation is distinct before and after masking (690 each). The complete output SHA-256 is `91ef1bb5ac6818d998c6097fb4f5d0e4aee1f236263adcb188f3ac71575142a0`. Use the text fields alone, and use only shared classes for a three-way transfer test. The three shared labels are position deviation (280 real, 115 simulated), grasping error (140, 18), and orientation deviation (60, 28). Additional simulated labels are timing error (23), step omission (17), and wrong target object (9). Only two real tasks have orientation deviations. Both domains come from the same project and annotation process.

The `text_masked` field masks all six class phrases case-insensitively, optionally plural, with the same placeholder. It cannot remove paraphrases, writing style, or all label cues. For example, 366 of the 480 real explanations start with the same five words. The `literal` flag supports a stricter check on naturally label-free reports. No test setting here recovers the original VQA benchmark.

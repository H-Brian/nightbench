# Independent target count

Recheck the expected counts directly from the [exploration](https://huggingface.co/datasets/TakuyaHiraoka/so101_pick_diverse_objects_rl_round1/tree/1b8ae961e180e288d8e2e043b4026477f613bc85) and [correction](https://huggingface.co/datasets/TakuyaHiraoka/so101_pick_diverse_objects_hil_round1/tree/9c6638fd71027d26b98524134436d7443030c48d) recordings. Supply each original meta/info.json and all data shards under cache/rl or cache/hil. No media required. The script checks aggregate input digests. Run here with Python 3.12 and PyArrow 22.0.0. Tests need the standard library only.

```sh
python -B -m unittest test_oracle
python -B oracle.py cache > fresh.json
diff -u oracle_counts.json fresh.json
```

For one dataset, append rl or hil to the command after the cache path. The 49 exploration attempts with positive terminal reward all belong to task index 0 (49 of 93). None of the eight task-index-1 attempts succeeded. All five mixed successes fall between IDs 34 and 43. The correction set has 563 attempts across 30 task IDs. It is a separate check without success selection.

Take each row as a start exactly once. Include its command and up to 99 following commands from the same attempt for horizon 100, or 29 for horizon 30. Count every six-component command once per appearance. Count distinct source rows by episode and position even when the numerical commands repeat. Padding contributes zero valid targets. This arithmetic checks the proposed indexing rule independently of any trainer, order, image decoder or optimizer. It cannot establish the actual commands seen by a trained checkpoint.

| Set | Horizon | Human / valid target slots | Human / valid if start is unmarked | Distinct unmarked rows retained if discarding entire chunks with any help |
|---|---:|---:|---:|---:|
| Exploration successes | 30 | 32,940 / 501,795 | 2,175 / 471,030 | 16,339 / 16,339 |
| Exploration successes | 100 | 109,800 / 1,501,150 | 24,750 / 1,416,100 | 16,339 / 16,339 |
| Correction | 30 | 2,333,595 / 4,698,945 | 203,170 / 2,566,221 | 86,907 / 86,907 |
| Correction | 100 | 7,733,790 / 13,692,650 | 2,269,048 / 8,211,443 | 76,865 / 86,907 |

Each of the five exploration handoffs follows at least 99 unmarked commands and continues to the end for at least 100 commands. The 99 windows that start just before each handoff contain 1 through 99 human targets, totaling 4,950. Five handoffs therefore put 24,750 real human targets into otherwise eligible robot-started windows. Another 24,750 slots would repeat human end commands if padding clamps to the final action. The identical counts are a coincidence of the episode structure. Only the first group contributes valid targets.

Rejecting every chunk with any help preserves all distinct unmarked commands at horizon 30 here but removes 10,042 of them at horizon 100. Even when every source command is retained somewhere, how many times each contributes can change.

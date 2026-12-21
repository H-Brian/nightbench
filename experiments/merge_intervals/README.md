# Rumi Robotics • Nightbench
## Which commands should I check after a video merge?

CPU reproducibility study, December 20, 2026. Numbers start at zero. Ranges include both ends.

**Keep the original recordings. On LeRobot 0.7.1, use `concatenate_videos=False` when combining recordings with different video clocks.** In a mixed-clock merge we constructed from 12 public attempts, command 2,250 loaded with both pictures belonging to command 256. That is a gap of 1,994 commands, or 199.4 seconds on this 10 Hz timeline. Skipping rows that throw an error would have kept that example.

We made the defective merge locally. These observations describe reading and editing software. They do not measure how prevalent the problem is, whether the original actions were synchronized at capture, how a model would learn or how an arm would move.

### A check a builder can run

With Python 3.12, PyAV 15.1.0 and PyArrow 22.0.0, use a trusted local LeRobot v3 dataset with standard MP4 paths.

```sh
python review.py /path/to/edited-copy
python intervals.py /path/to/edited-copy
```

The first command prints a review list. The second emits the same timing evidence as JSON. Both read the command tables and video packet headers without rewriting files, checking picture content or training a model. Keep time warnings separate from confirmed read failures. Test flagged rows with the same decoder used for training and compare each picture and command to the immediate inputs. If the source is missing or images were re-encoded, an exact identity check may be inconclusive. Retain the originals and write any new merge to a fresh directory.

### Fresh trials on public recordings

The [boxcutter tray collection](https://huggingface.co/datasets/manavgoel4/molmo_act2_boxcutter_tray/tree/0b2c9bf13f243039c013e60a8dd4b5e3a9e22836) contains 50 attempts with a B601 follower, two color cameras and 10 commands per second. The publisher documents swapped camera labels. We compared each stored stream to the same key throughout. No physical view was inferred.

We used the editor to retain attempt 0 with the clock-preserving change in [5461](https://github.com/huggingface/lerobot/pull/5461) and attempts 1–11 with released LeRobot. The two clips used 10,240 and 90,000 ticks per second. Both nominally ran at 10 fps. This deliberately isolates the merge operation. Trimming both sides with 0.7.1 produced the same clock, our matching control. The reference is what each edited input returned immediately before merging.

| Operation | Both views and action matched | Reader exceptions | Different images with correct action |
|---|---:|---:|---:|
| 0.7.1, default forward | 241 | 2,426 | 1 |
| 0.7.1, separate files, forward | 2,668 | 0 | 0 |
| 0.7.1, separate files, reverse | 2,668 | 0 | 0 |
| 5461, concatenate forward | 2,668 | 0 | 0 |
| [5579](https://github.com/huggingface/lerobot/pull/5579), concatenate forward | 2,668 | 0 | 0 |

The reverse default merge failed before any rows could be tested (ValueError, errno 22). Both fixes built in reverse too. We checked 83 reverse rows per fix, all matching. Each matching-clock control passed its 82 forward or 83 reverse sampled reads. Counts in the table cover every row using TorchCodec 0.7.0. Reverse separate files were checked by rotating the fully verified forward output. PyAV independently confirmed the wrong pair and checked eight selected rows for each forward remedy. No extrapolation from samples.

* Rows 0–240 were correct. Both cameras independently raised FrameTimestampError on 241–2,249 and 2,251–2,667. Row 2,250 returned different pictures that exactly matched the earlier input on both readers. We checked the action against both positions too.
* The reader uses a time tolerance of 0.0001 seconds. The join wrote the wrong scale for the second video's times. All 2,668 pictures per stream were present. One unintended picture still landed precisely where the reader was looking.
* The checked upstream main and both comparison bases reproduced the same forward timing pattern and the reverse build failure. Their public-data readers were sampled, with 11 matching and 71 exceptions per forward output. Only the release default received the full broken-output census. Branch tests used pinned source overlays for editing with the same released reader for comparison.
* The clock issue and separate-files workaround were already documented in [LeRobot 5576](https://github.com/huggingface/lerobot/issues/5576). 5461 also preserves the clock during edits. 5579 addresses concatenation. Both were open proposals when checked. See [source pins](sources.json). Their success with these inputs gives no guarantee for other encoders or timestamp origins.

### A different problem before the merge

Each original stream had 10,319 video frames for 10,249 commands. All commands had a unique time match. Comparing global file positions would put 6,352 later rows in doubt, beginning at row 3,897. Episode start times already account for the extra video. Three intervals deserve attention.

| Attempt | Command range | Commands | Frame periods in video interval |
|---|---|---:|---:|
| 17 | 3,709–3,896 | 188 | 215 |
| 35 | 7,467–7,674 | 208 | 228 |
| 41 | 8,639–8,817 | 179 | 202 |

Both readers matched the recorded actions and the sequentially decoded pictures at the declared times on all 575 rows plus nine neighboring checks. No independent physical synchronization labels were available. The origin of the extra footage is unknown.

Retaining any one of these attempts in isolation failed the [duration assertion](https://github.com/huggingface/lerobot/blob/7b8becc3678ce997f3ed942d2f46db538642b266/src/lerobot/datasets/dataset_tools.py#L948-L952). All six immediately adjacent attempts trimmed successfully. Even deleting only attempt 0 failed because the editor rebuilt a file that included 17. Both PRs still failed the attempt 17 test. Excluding all three worked as a diagnostic control.

**When you only need a subset, select episodes at read time.** Passing `episodes=[17, 35, 41]` into LeRobotDataset preserved all 575 actions and both images relative to the unfiltered reader. Selecting attempts 1–49 exposed 10,008 commands and all 98 first and last row comparisons passed. This leaves the source intact. It does not produce an exported subset or recompute training statistics.

### Fresh numbered controls

Two separate synthetic cameras encoded the command and camera ID into every image. A had 24 commands and B kept 400 after trimming away a separate 24-command attempt. The surviving commands did not overlap. Video clocks were 15,360 and 90,000 ticks per second at 30 fps. All 424 pictures in each file retained the right linear order. Both readers reported the following.

| Forward 0.7.1 | Rows matched | Timestamp errors | Wrong returned marker |
|---|---:|---|---|
| Both clocks changed at the join | 24 | 24–374 and 376–423 | Row 375 showed row 64 in both views |
| Only wrist clock changed | 24 | Same ranges, wrist only | Row 375 showed row 64 in wrist only |
| Separate files or matching clocks | 424 | None | None |

In the wrist-only test all 424 top requests succeeded, including separate queries after a full-row error. Row 375 pairs command ID 415 with picture ID 104. Reversing the mixed inputs failed during concatenation. Separate files and same-clock controls matched in both orders. Each fix yielded 424 correct pairs in both orders, including when it made its own fresh trim. The two bases and pinned main reproduced release behavior. The marker experiment exercises both readers fully. No commands were sent to hardware.

### How far timing can take us

The scan sorts presentation times within each camera file, then compares them with each episode origin plus the command's stored timestamp. It looks for missing, multiple and reused times. It only suggests an alternative file position under a contiguous, count-matched layout. Results are candidates for source comparison. Counts are packet counts and presume one picture per packet. Reading all headers is cheaper in decoding work than reading all pixels, but the prototype still loads the tables and time arrays into memory. No runtime claim.

* Delaying just wrist pictures 8–15 by two clock ticks preserved frame count and average fps. Both readers rejected exactly those eight rows. Inspect's metadata and repeat lines were clear, and lerobot-doctor's video check was silent. Our scan and embodied-sync both found the eight affected times.
* Reversing wrist markers 8–15 left the timeline perfect. All eight were wrong. One repeated marker also passed timing but was caught by the repeat check. Camera timing cannot establish identity.
* Changing only the last picture duration lowered the reported average to 29.99756 fps. All 24 commands still matched. Our bounded repeat-count prototype checked both views where Inspect checked one. It keeps the rate notice, tests each selected query and verifies decoded times at the reader tolerance. A separate reordered-packet control matched all 24 commands on both readers.
* We **reanalyzed existing files** from two prior [eraser task](https://huggingface.co/datasets/makermods/eraser_place_unblurry_real/tree/325b5699c85050a970aac4756da7689b098299a2) groups with both proposed fixes. The prototype decoded 24 of 24 sampled camera clips for repeat analysis versus zero for stock Inspect. These are four overlapping outputs, not 24 independent trials. Stock and candidate each covered six of six clips on each new corrected 10 Hz output. On defective joins, the candidate could still inspect the first intact attempt. Coverage describes individual clips only. Source checks on the earlier task were not rerun.

### Removing a compressed picture can damage later reads

We deliberately removed one video packet from only the synthetic wrist track. Removing picture 12 made commands 12–14 throw and command 15 return wrist marker 8 on both readers. TorchCodec also threw an IndexError at the last command. The timing scan localized the missing picture at 12. A video reader may depend on preceding images to reconstruct the next one.

We explored 21 more deletion positions with an independently decodable frame every four pictures. Then we kept the rules fixed and tested all 22 interior deletions on another 24-command recording with an independently decodable frame every eight pictures. Each edit removed one packet. The table covers the latter 528 row reads per backend. A row needs review if the reader throws, a marker differs, or a marker cannot be read confidently.

| Reader | Rows needing review | Checking only missing time | Checking through the frame before the next independent picture, plus the last row | Extra rows reviewed |
|---|---:|---:|---:|---:|
| PyAV | 73 | 22 | 73 | 41 |
| TorchCodec | 90 | 22 | 90 | 24 |

TorchCodec's 90 comprised 34 timestamp errors, 22 index errors, 31 different wrist markers and three unreadable markers. PyAV's 73 comprised 34 timestamp errors, 35 different wrist markers and four unreadable markers. Checking the last row added no value for PyAV here. These are deliberate corruptions of highly similar clips using a single encoder. The broader rule guides manual review, cannot prove exactly which rows are broken, and should not delete anything.

### Where Nightbench helps

[lerobot-doctor](https://github.com/jashshah999/lerobot-doctor) correctly warned about the public merge's rate and the original frame surplus. [DataDoctor](https://github.com/ForgeAI-Robotics/DataDoctor/tree/7e3e610f20f93f56c5815aaec1868574b266a280) full mode counted 2,427 gaps per joined stream. [embodied-sync](https://github.com/anicut-ai/embodied-sync/tree/c5ade42a61ab595e55e175f8d80272582f4d8df0) counted 2,666 projected timing violations and 11 boundary faults per stream. Those metrics answer different questions from counting 2,426 actual read errors and identifying the one wrong returned image. Both accepted the separate-file control. Both flagged the original file, where the surplus mattered for editing. Inspect's timing line was clear and its repeat check uncertain for the bad join. Related upstream work includes [compatibility checks](https://github.com/huggingface/lerobot/pull/5283) and a [depth video decoding issue](https://github.com/huggingface/lerobot/pull/5377). We did not run those changes.

**Next step — a small optional Inspect comparison against saved sources.** A generic warning already exists elsewhere. The useful output is which camera and commands to replay, whether a picture actually changed, whether reading or editing failed, and how to validate a less disruptive workflow. Stop short of an automatic repair or standalone product. Next test whether a builder can supply the original and the edited copy with an unambiguous mapping. Without that mapping, report uncertainty.

[Reproduction and evidence index](RUN.md)

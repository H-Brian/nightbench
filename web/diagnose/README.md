# Nightbench diagnostic

[Open the diagnostic](https://rumirobotics.com/diagnose/) and paste a public LeRobot repository URL or owner/name. A full commit in a tree URL selects a fixed revision. The saved PushT example includes its source revision. JSON contains the evidence and current coverage settings.

## Interpreting the result

- **Checked** means the named structural test ran without a finding. **Review** calls for inspection. **Unverified** means there was insufficient evidence.
- Camera checks compare declared frame rates and shapes and look for matching MP4 paths. They cannot confirm contents, view roles, alignment, or complete video coverage.
- Split ranges are half-open episode intervals. State and action sequences are hashed together as float64 values in stored frame order. Matching episodes warrant review. Shared source recordings, partial repeats, and near matches can escape detection.
- Motion checks require sequential episode and frame IDs, finite state and action vectors, and consistent widths. Timestamp spacing tolerance is 10%. Check constant commands for intentional holds.
- Coverage counts distinct command positions inside full windows across every episode, resetting at each boundary. A command can be covered even if its image is never used as a starting frame. This estimate does not measure performance.

## Running locally

From the repository root run `python -m http.server 8000 -d web` and open http://localhost:8000/diagnose/ in a modern browser. Run `node --test web/diagnose/test.mjs` with Node 24. The production site provides the optional font and companion guides. The bundled Parquet reader comes from the Nightbench Space. See NOTICE.txt.

The browser contacts Hugging Face directly without credentials. No telemetry or automatic feedback submissions. Scans stop after three minutes. Limits include 48 data files, 32 MiB compressed table bytes, 350,000 rows, 5,000 episodes, and 16 million declared scalar motion values. Files with embedded images count toward the byte limit. When full scan limits are exceeded, select up to eight known-size data tables spread across sorted paths within 24 MiB; check up to 50,000 rows, with per-table decoded-memory limits. This is a deterministic sample, not a statistically representative random sample. Only within-table row integrity and adjacent timestamps are checked. Whole-episode duplicate, split-leakage, and training-budget checks remain unverified. Oversized individual tables or unsupported exports can still return metadata only. Use the local Inspector for more detailed checks.

Shared URLs use `?dataset=owner%2Fname&revision=<full SHA>` and rerun the pinned public revision. The saved example uses `?example=pusht`. URLs contain only public identifiers; no credentials, report contents, or feedback are automatically sent.

## Publishing the two browser copies

Use `python web/diagnose/sync-surfaces.py --website /path/to/webroot --space /path/to/space` from the canonical Nightbench revision; review the generated Space and website diffs, retain the surrounding study pages, and test the saved and live reports before deploying. The website host uses cookie-free aggregate page analytics; the diagnostic itself has no telemetry.

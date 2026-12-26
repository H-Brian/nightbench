# Nightbench changes

## 0.5.0 · 26 December 2026

- Require selected checks to clear with `nightbench inspect --require`. Missing coverage is explicit in text and JSON reports.
- Run a baseline and three individual recording problems with `--demo --case`. The original combined demo remains the default.
- [Copy a GitHub Actions example](examples/nightbench.yml) and [test your policy](CHECK.md) on CPU.

Existing Inspect commands keep the same exit behavior when no checks are required. Demo JSON adds a case identifier. The selected coverage policy adds a coverage object only when requested. This version is distributed from GitHub.

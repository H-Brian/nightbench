# Nightbench changes

## 0.6.0 · 26 December 2026

- Shared public dataset and revision links; saved example quick start.
- Bounded deterministic motion-table sampling for oversized datasets, with explicit coverage and no dataset-wide clearance.
- `nightbench --version`, full optional-dependency and browser CI, distribution name `nightbench`. The earlier pinned GitHub archives remain available.
- This version is distributed through GitHub until a PyPI release is verified.

## 0.5.0 · 26 December 2026

- Require selected checks to clear with `nightbench inspect --require`. Missing coverage is explicit in text and JSON reports.
- Run a baseline and three individual recording problems with `--demo --case`. The original combined demo remains the default.
- [Copy a GitHub Actions example](examples/nightbench.yml) and [test your policy](CHECK.md) on CPU.

Existing Inspect commands keep the same exit behavior when no checks are required. Demo JSON adds a case identifier. The selected coverage policy adds a coverage object only when requested. This version is distributed from GitHub.

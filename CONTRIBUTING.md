# Contributing

We welcome reproducible recording failures, false alarms, and missing checks.
Open a [field report](https://github.com/H-Brian/nightbench/issues/new?template=inspect.md) and include the exact dataset/model revision, Nightbench version, safe minimal example, expected and observed result, and how the finding changes a training decision.

Use a virtual environment: `python -m pip install -e '.[video,processor,hub]'`. Run `python -m unittest discover -s tests -v` and `node --test web/diagnose/test.mjs` (Node 24). Add a synthetic regression when correcting a check. Do not submit private recordings, tokens, or identifying file paths. Distinguish simulated, publisher-labeled, and physical observations. See [research roadmap](RESEARCH.md) and [tool notes](TOOLS.md).

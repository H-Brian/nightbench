# Check recordings before training

Try four tiny LeRobot v3 examples, then require the checks that matter for your own recordings. The examples run locally with two episodes and 80 command rows each. Nightbench creates temporary Parquet data and metadata, runs the actual inspector, and removes the files. No camera files, robot, model, or GPU are needed.

## Install

Use Python 3.10 or newer in an active virtual environment. This command installs the current main branch from GitHub. For reproducible CI, replace refs/heads/main.zip with a verified commit SHA followed by .zip. Git is optional.

```sh
python -m pip install 'nightbench @ https://github.com/H-Brian/nightbench/archive/refs/heads/main.zip'
nightbench inspect --demo --case baseline
```

To develop from a checkout, use `python -m pip install -e '.[video,processor]'` and run `python -m unittest discover -s tests -v`. The [video guide](INSPECT.md) covers local camera sampling and targeted reads.

## Change one thing at a time

```sh
nightbench inspect --demo --case short-video
nightbench inspect --demo --case duplicate
nightbench inspect --demo --case constant
```

| Case | What changes relative to baseline | What to investigate |
|---|---|---|
| `baseline` | Two different motions and 40 declared frames per episode | Five checks clear. Camera decoding, camera order, and model matching stay skipped. |
| `short-video` | A 39-frame span for 40 rows in episode 0 | Check the recording boundary. The next episode may supply the wrong image. Split coverage becomes uncertain. |
| `duplicate` | Episode 1 repeats episode 0's full movement | Compare the demonstrations before measuring generalization. The copy crosses the train/test split. |
| `constant` | A constant sensor has a saved standard deviation of 0.000001 | Check the statistics calculation before using the saved spread to normalize values. |

Omit `--case` to see all three problems together. A short declared span is a lead to investigate. These examples do not establish that a real picture was dropped or that a robot failed.

## Use your data

Set the path to the **directory containing meta/info.json**. Run a readable report first, then save the same checks as JSON. The final example requires two specific checks and also flags other review or uncertain results.

```sh
nightbench inspect ./recordings
nightbench inspect ./recordings --format json > review.json
nightbench inspect ./recordings --require timing duplicates --fail-on-review --format json > review.json
```

- `--require` makes each named check mandatory. A missing, skipped, uncertain, or flagged check blocks a pass. This flag does not activate extra modes. For example, use `--split split.json --require split` to test your own allocation.
- `--fail-on-review` additionally flags any review or uncertainty and skipped requested video checks. It does not require every optional check to run.
- `nightbench inspect --help` lists the available check IDs. Use `nightbench inspect` for this workflow. The older `nightbench check` command specifically examines split connections.

| Exit | Meaning |
|---|---|
| 0 | No error and the selected policy passed. Without a policy, reviews are informational. |
| 1 | A required check did not clear or the selected review policy failed. Read the report. |
| 2 | Invalid arguments, invalid input, or a check error. See stderr. A report may be unavailable. |

To exercise exit 1, run `nightbench inspect --demo --case short-video --require timing duplicates --format json`. The JSON contains each check's message, details, and status. With `--require` it also includes this field.

```json
{
  "coverage": {
    "required": ["timing", "duplicates"],
    "unmet": {"timing": "review"}
  }
}
```

An empty `unmet` map applies only to the named checks. Other checks can still raise a review or an error. **Use the process exit code for automation.** A clean report cannot prove full image alignment, independent train/test samples, or successful task completion.

## Add a pull request check

Copy [examples/nightbench.yml](examples/nightbench.yml) to `.github/workflows/nightbench.yml` in the repository with the recordings. Edit the folder and path filter. The template expects a small, checked-in dataset with local metadata, Parquet rows, and video declarations. It checks duration metadata and duplicated movements without decoding videos. For data without video features, remove `timing` from your dataset's required checks.

Try the workflow manually first. Check that the baseline passes and your review policy behaves as expected. GitHub displays the status of each check in the job summary. The full report stays in the runner's temporary directory. Use local checks for private recordings that should stay off hosted runners.

[Inspect guide](INSPECT.md) · [Browser diagnostic](https://rumirobotics.com/diagnose/) · [Known recording failures](experiments/inspect_comparison/)

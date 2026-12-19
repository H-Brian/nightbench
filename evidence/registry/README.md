# Nightbench evidence registry

Each finding records a specific claim, the conditions tested, what happened and how far the result can be generalized. Use `observation` for direct measurements and `interpretation` for the conclusion. A later experiment can replace a conclusion while preserving earlier evidence.

## Read the records

Run these commands from the `evidence` directory using Python 3.11 or newer. Only the standard library is needed. No network, robot or model weights are needed.

```sh
python registry/registry.py check
python registry/registry.py list
python registry/registry.py list --all
```

The default list shows only current findings. Follow up with `python registry/registry.py show NB-001`, substituting an ID from the list. This prints the scope, evidence type, verdict, counts, caveat, inputs, local evidence hashes and history.

The SQLite database also supports queries. For example, this groups current records by evidence type and verdict.

```sql
SELECT evidence_type, verdict, count(*) AS findings
FROM current_findings
GROUP BY evidence_type, verdict;
```

Tables are `findings`, `counts`, `input_refs` and `evidence`. Join each child table's `finding` to `findings.id`.

## Check a new input revision

Take an input ID from a finding's `input_refs` lines. Supply the exact revision you want to compare. For example, if your input is called `arm-demo` and a publisher announces `v2`, run

```sh
python registry/registry.py stale arm-demo v2
```

The command compares strings and shows which current findings use a different revision. It returns 0 for all matches, 1 for any difference and 2 for errors such as an unknown input. A difference is a reason to review the result. The earlier finding still describes its original version. The command never contacts publishers, edits records, decides which revision is newer or runs experiments. This prototype has no scheduler. A maintainer or external process must supply new revisions.

## Add evidence and preserve history

Edit `registry/findings.json`, a JSON array. Here is an illustrative record with fictional evidence. Replace the example with real inputs, files and measurements.

```json
{
  "id": "EXAMPLE-1",
  "claim": "The controller reaches the target on all three starts.",
  "scope": "Three fixed starts in simulator v1",
  "evidence_type": "simulation",
  "verdict": "not supported",
  "observation": "Two of the three starts reached the target.",
  "interpretation": "The controller failed on the third layout.",
  "caveat": "Three layouts cannot estimate performance on other tasks.",
  "checked": "2026-12-19",
  "inputs": [{"id": "arm-demo", "ref": "v1", "url": "https://example.org/arm-demo/v1"}],
  "evidence": ["example/trials.csv"],
  "counts": {"attempts": 3, "hits": 2},
  "supersedes": null
}
```

- Use a new stable ID for every record. Append a correction with `supersedes` set to the current ID for that claim. Keep old records in order. Give new evidence a new path and retain previous files. For a separate research question, omit `supersedes`.
- State the actual check date as YYYY-MM-DD. Use nonempty text for evidence type and verdict. Optional counts are nonnegative integers. Report rates, spread, units and denominators in the observation.
- Include at least one input and one evidence path. Use a consistent input ID across records, an exact revision or digest and a public HTTPS URL pinned to that revision where possible. Evidence paths use forward slashes and start at the evidence directory. Keep the registry database itself out of evidence.
- Run `python registry/registry.py build` and then `python registry/registry.py check`. Building over an existing database requires earlier records, their order and linked file contents to match. The new database replaces the old one only after successful validation. Retain a versioned copy of each release.

## What the check establishes

The checker compares the JSON fields, references and counts with SQLite, recomputes SHA-256 for the local evidence files and checks database integrity. It detects accidental changes against that snapshot. A fresh build without a previous database creates a new baseline. Anyone who can replace both the database and files can change that baseline. The check cannot independently establish scientific validity, confirm a remote URL matches its stated revision or certify that an experiment ran. Use each study's own reproduction instructions for those checks.

Run `python registry/test_registry.py -v` for isolated offline tests of revision checks, update history, invalid input and changed evidence.

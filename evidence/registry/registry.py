"""Index authored findings and verify local supporting files. Standard library only."""
import argparse
import hashlib
import json
import os
import re
import sqlite3
import sys
import tempfile
from contextlib import closing
from datetime import date
from pathlib import Path, PurePosixPath
from urllib.parse import urlsplit


FIELDS = "id claim scope evidence_type verdict observation interpretation caveat checked".split()
COLUMNS = {
    "findings": FIELDS + ["supersedes"],
    "input_refs": ["finding", "input_id", "ref", "url"],
    "evidence": ["finding", "path", "sha256"],
    "counts": ["finding", "label", "value"],
}
SCHEMA = """
CREATE TABLE findings (
    id TEXT PRIMARY KEY, claim TEXT, scope TEXT, evidence_type TEXT, verdict TEXT,
    observation TEXT, interpretation TEXT, caveat TEXT, checked TEXT,
    supersedes TEXT UNIQUE REFERENCES findings(id)
);
CREATE TABLE input_refs (
    finding TEXT REFERENCES findings(id), input_id TEXT, ref TEXT, url TEXT,
    PRIMARY KEY(finding,input_id)
);
CREATE TABLE evidence (
    finding TEXT REFERENCES findings(id), path TEXT, sha256 TEXT,
    PRIMARY KEY(finding,path)
);
CREATE TABLE counts (
    finding TEXT REFERENCES findings(id), label TEXT, value INTEGER,
    PRIMARY KEY(finding,label)
);
CREATE VIEW current_findings AS
SELECT * FROM findings WHERE id NOT IN
    (SELECT supersedes FROM findings WHERE supersedes IS NOT NULL);
"""


def require(ok, why):
    if not ok:
        raise ValueError(why)


def nonempty(s):
    return isinstance(s, str) and bool(s.strip())


def unique_keys(items):
    result = dict(items)
    require(len(result) == len(items), "duplicate key in JSON")
    return result


def digest(root, path):
    require(nonempty(path) and "\\" not in path, "use a relative POSIX evidence path")
    rel = PurePosixPath(path)
    require(not rel.is_absolute() and ".." not in rel.parts and str(rel) == path,
            f"unsafe or unclean path {path}")
    file = (root / path).resolve()
    require(file.is_relative_to(root) and file.is_file(), f"missing or unsafe evidence: {path}")
    with file.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def collect(folder):
    records = json.loads((folder / "findings.json").read_text(encoding="utf-8"),
                         object_pairs_hook=unique_keys)
    require(isinstance(records, list) and records, "expected a nonempty JSON array")
    rows = {t: [] for t in COLUMNS}
    dates, replaced = {}, set()
    for n, record in enumerate(records, 1):
        require(isinstance(record, dict), f"record {n} is not a JSON object")
        require(not set(record) - set(FIELDS) - {"supersedes", "counts", "inputs", "evidence"},
                f"unknown field in record {n}")
        for key in FIELDS:
            require(nonempty(record.get(key)), f"record {n} missing text field {key}")
        code, day, prior = record["id"], record["checked"], record.get("supersedes")
        require(re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9._-]*", code) and code not in dates,
                f"duplicate or invalid finding ID {code}")
        require(date.fromisoformat(day).isoformat() == day, f"{code}: use YYYY-MM-DD")
        if prior is not None:
            require(nonempty(prior) and prior in dates and prior not in replaced
                    and dates[prior] <= day, f"{code}: supersede an earlier current record")
            replaced.add(prior)
        dates[code] = day
        rows["findings"].append(tuple(record[k] for k in FIELDS) + (prior,))
        for key in ("inputs", "evidence"):
            require(isinstance(record.get(key), list) and record[key], f"{code}: missing {key}")
        for src in record["inputs"]:
            require(isinstance(src, dict) and set(src) == {"id", "ref", "url"}
                    and all(map(nonempty, src.values())), f"{code}: input requires id, ref and url")
            url = urlsplit(src["url"])
            require(url.scheme == "https" and url.hostname and not url.username,
                    f"{code}: use public HTTPS URLs")
            rows["input_refs"].append((code, src["id"], src["ref"], src["url"]))
        for path in record["evidence"]:
            rows["evidence"].append((code, path, digest(folder.parent, path)))
        counts = record.get("counts", {})
        require(isinstance(counts, dict), f"{code}: counts must be an object")
        for name, value in sorted(counts.items()):
            require(nonempty(name) and type(value) is int and 0 <= value < 2**63,
                    f"{code}: counts must be nonnegative integers")
            rows["counts"].append((code, name, value))
    return rows


def readonly(path):
    return closing(sqlite3.connect(path.as_uri() + "?mode=ro&immutable=1", uri=True))


def verify(db, expected, append=False):
    require(db.execute("PRAGMA integrity_check").fetchone() == ("ok",), "SQLite integrity error")
    require(not db.execute("PRAGMA foreign_key_check").fetchall(), "broken reference")
    found = [row[0] for row in db.execute("SELECT id FROM findings ORDER BY rowid")]
    require(found, "empty registry")
    for table, columns in COLUMNS.items():
        sql = f"SELECT {','.join(columns)} FROM {table} ORDER BY rowid"
        old = db.execute(sql).fetchall()
        new = expected[table]
        if append:
            new = [r for r in new if r[0] in set(found)]
        if old != new:
            detail = next((a[0] for a, b in zip(old, new) if a != b), "row count")
            raise ValueError(f"{table} mismatch ({detail}). Check the JSON and evidence hashes.")
    if append:
        require(found == [r[0] for r in expected["findings"][:len(found)]],
                "append new records after existing ones")


def build(path, rows):
    if path.exists():
        with readonly(path) as old:
            verify(old, rows, append=True)
    with tempfile.TemporaryDirectory(dir=path.parent) as area:
        tmp = Path(area) / path.name
        with closing(sqlite3.connect(tmp)) as db:
            db.execute("PRAGMA foreign_keys=ON")
            db.executescript(SCHEMA)
            with db:
                for table, columns in COLUMNS.items():
                    marks = ",".join("?" * len(columns))
                    db.executemany(f"INSERT INTO {table} VALUES ({marks})", rows[table])
            verify(db, rows)
        os.replace(tmp, path)


def history(db, code):
    db.row_factory = sqlite3.Row
    chain = []
    while code:
        require(code not in chain, "cycle in history")
        row = db.execute("SELECT * FROM findings WHERE id=?", (code,)).fetchone()
        require(row, f"unknown finding {code}")
        chain.append(code)
        if len(chain) == 1:
            for field in FIELDS:
                print(field, row[field], sep="  ")
            for t in ("counts", "input_refs", "evidence"):
                for detail in db.execute(f"SELECT * FROM {t} WHERE finding=?", (code,)):
                    print(t, *detail[1:], sep="  ")
        code = row["supersedes"]
    print("Prior versions (latest first)", *chain[1:] or ["none"])
    code = chain[0]
    while newer := db.execute("SELECT id FROM findings WHERE supersedes=?", (code,)).fetchone():
        code = newer[0]
        require(code not in chain, "cycle in history")
        chain.append(code)
        print("Superseded by", code)


def main(argv=None, folder=Path(__file__).resolve().parent):
    cli = argparse.ArgumentParser(description=__doc__)
    sub = cli.add_subparsers(dest="cmd", required=True)
    for name in ("build", "check"):
        sub.add_parser(name)
    sub.add_parser("list").add_argument("--all", action="store_true")
    sub.add_parser("show").add_argument("id")
    stale = sub.add_parser("stale", help="compare a supplied revision to current records")
    stale.add_argument("input_id")
    stale.add_argument("ref")
    args = cli.parse_args(argv)
    path = folder / "registry.sqlite3"
    if args.cmd in ("build", "check"):
        rows = collect(folder)
        if args.cmd == "build":
            build(path, rows)
        with readonly(path) as db:
            verify(db, rows)
        print("Verified", len(rows["findings"]), "findings and", len(rows["evidence"]),
              "local evidence references.")
        return 0
    with readonly(path) as db:
        if args.cmd == "list":
            src = "findings" if args.all else "current_findings"
            for row in db.execute(f"SELECT id, checked, verdict, claim FROM {src} ORDER BY id"):
                print(*row, sep="  ")
        if args.cmd == "show":
            history(db, args.id)
        if args.cmd == "stale":
            require(nonempty(args.ref), "provide an input revision")
            rows = db.execute("""
                SELECT finding, ref FROM input_refs JOIN current_findings ON id=finding
                WHERE input_id=? ORDER BY finding""", (args.input_id,)).fetchall()
            require(rows, f"unknown current input {args.input_id}")
            for code, ref in rows:
                print(code, "match" if ref == args.ref else "review", args.input_id,
                      "recorded", ref, "supplied", args.ref)
            return int(any(ref != args.ref for _, ref in rows))
    return 0


if __name__ == "__main__":
    try:
        sys.exit(main())
    except (ValueError, sqlite3.Error, OSError, RuntimeError) as err:
        print("Registry error:", err, file=sys.stderr)
        sys.exit(2)

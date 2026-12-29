"""Integrity-checked artifacts, strict JSON, and Experiment 10 paths."""
import csv
import hashlib
import json
import os
import time
from pathlib import Path

from .reuse import HOME, exp09


def digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(",", ":"),
                                     allow_nan=False).encode()).hexdigest()


def read(path):
    def unique(pairs):
        result = {}
        for key, value in pairs:
            if key in result:
                raise ValueError(f"Duplicate JSON key {key}")
            result[key] = value
        return result
    return json.loads(Path(path).read_text(encoding="utf-8-sig"), object_pairs_hook=unique)


def write(path, value):
    path = Path(path).resolve()
    if not path.is_relative_to(HOME):
        raise ValueError("Outputs must stay inside Experiment 10")
    # Windows scanners can briefly hold an existing checkpoint during atomic replace.
    # Keep the original checkpoint intact and bound the retry; Linux errors propagate.
    for attempt in range(5):
        try:
            exp09()["storage"].write(path, value)
            return
        except PermissionError:
            if os.name != "nt" or attempt == 4:
                raise
            time.sleep(.05 * (attempt + 1))


def text(path, content):
    path = Path(path).resolve()
    if not path.is_relative_to(HOME):
        raise ValueError("Outputs must stay inside Experiment 10")
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(content, encoding="utf-8")


def table(path, rows, columns=None):
    fields = columns or list(dict.fromkeys(k for row in rows for k in row))
    path = Path(path).resolve()
    if not path.is_relative_to(HOME):
        raise ValueError("Outputs must stay inside Experiment 10")
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields or ["status"])
        writer.writeheader()
        writer.writerows(rows)


def checked(path, expected):
    record = read(path)
    if record.get("key") != expected or record.get("checksum") != digest(record.get("value")):
        raise ValueError(f"Record identity/checksum mismatch: {path}")
    return record["value"]


def source_hashes(source):
    return {p.name: hashlib.sha256(p.read_bytes().replace(b"\r\n", b"\n")).hexdigest()
            for p in sorted((Path(source) / "experiment09").glob("*.py"))}

"""Persistent process locks and atomic checkpoint publication."""
import hashlib
import errno
import json
import os
import tempfile
from contextlib import contextmanager
from pathlib import Path

HOME = Path(__file__).resolve().parents[1]


def fingerprint(value):
    payload = json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False)
    return hashlib.sha256(payload.encode()).hexdigest()


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def write(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, name = tempfile.mkstemp(dir=path.parent, prefix=".pending-")
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as f:
            json.dump(value, f, allow_nan=False, separators=(",", ":"))
            f.flush()
            os.fsync(f.fileno())
        os.replace(name, path)
    finally:
        Path(name).unlink(missing_ok=True)


@contextmanager
def lock(path, blocking=True):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a+b") as f:
        f.seek(0)
        if os.name == "nt":
            import msvcrt
            try:
                msvcrt.locking(f.fileno(), msvcrt.LK_LOCK if blocking else msvcrt.LK_NBLCK, 1)
            except OSError as exc:
                raise BlockingIOError(str(path)) from exc
        else:
            import fcntl
            flags = fcntl.LOCK_EX | (0 if blocking else fcntl.LOCK_NB)
            try:
                fcntl.lockf(f, flags)
            except OSError as exc:
                if exc.errno not in (errno.EACCES, errno.EAGAIN):
                    raise
                raise BlockingIOError(str(path)) from exc
        yield


def checked(path, key):
    record = read(path)
    if record["key"] != key or record["checksum"] != fingerprint(record["value"]):
        raise ValueError(f"Invalid or incompatible record: {path}")
    return record["value"]


def publish(path, key, value):
    write(path, dict(key=key, checksum=fingerprint(value), value=value))

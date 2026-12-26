"""Recoverable metadata-first publication for a user template and its sidecar.

The lock has a stable name and is never unlinked: a waiter must lock the same
inode as a newcomer. Backups are hard links, so restoring one also restores
its original identity. The completion marker is a second link to the journal.
"""

from __future__ import annotations

import errno
import hashlib
import json
import os
import re
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path
from typing import Any

from .publication import Output, _identity

_RECORD = re.compile(r"\.stella-([a-z0-9][a-z0-9._-]*)\.(pending|complete)")
_STAGE = re.compile(r"\.stella-[a-z0-9_]+")
_NOFOLLOW = getattr(os, "O_NOFOLLOW", 0)


def user_template_paths(directory: Path) -> list[Path]:
    """Include transactions even if their .stmx does not (yet) exist."""
    if not directory.exists():
        return []
    paths = set()
    for path in directory.resolve(strict=True).iterdir():
        record = _RECORD.fullmatch(path.name)
        if record:
            paths.add(path.with_name(record[1] + ".stmx"))
        elif path.suffix == ".stmx":
            paths.add(path)
    return sorted(paths)


def _private(model: Path, suffix: str) -> Path:
    return model.with_name(f".stella-{model.stem}.{suffix}")


def _backup(member: Path) -> Path:
    # Keep the extension: demo.meta.json and demo.meta.stmx are different pairs.
    return member.with_name(f".stella-{member.name}.backup")


def _members(model: Path) -> tuple[Path, Path]:
    return model.with_suffix(".meta.json"), model


def _read(path: Path, identity: tuple[int, int]) -> bytes:
    fd = os.open(path, os.O_RDONLY | _NOFOLLOW | getattr(os, "O_BINARY", 0))
    with os.fdopen(fd, "rb") as stream:
        item = os.fstat(fd)
        if (item.st_dev, item.st_ino) != identity or _identity(path) != identity:
            raise ValueError(f"File changed: {path}")
        return stream.read()


def _signature(path: Path) -> list | None:
    identity = _identity(path)
    if identity is None:
        return None
    return [*identity, hashlib.sha256(_read(path, identity)).hexdigest()]


def _require(condition: bool, path: Path) -> None:
    if not condition:
        raise ValueError(f"Cannot verify ownership of {path}")


def _binding(model: Path, record: Path) -> list:
    directory = model.parent.stat()
    return [model.name, directory.st_dev, directory.st_ino, *_identity(record)]


def _prepare(model: Path, outputs: list[Output]) -> Path:
    record = _private(model, "pending")
    members = []
    for output, expected_path in zip(outputs, _members(model), strict=True):
        _require(output.path == expected_path, output.path)
        output.check()
        _require(_identity(_backup(output.path)) is None, _backup(output.path))
        _require(_identity(output.stage) == output.stage_id, output.stage)
        members.append(
            {
                "before": _signature(output.path),
                "after": _signature(output.stage),
                "stage": output.stage.name,
            }
        )
    fd = os.open(record, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
    with os.fdopen(fd, "wb") as stream:
        data = json.dumps([_binding(model, record), members]).encode()
        stream.write(hashlib.sha256(data).hexdigest().encode() + b"\n" + data)
        stream.flush()
        os.fsync(fd)
    for member, path in zip(members, _members(model), strict=True):
        if member["before"] is not None:
            backup = _backup(path)
            os.link(path, backup, follow_symlinks=False)
            _require(_signature(backup) == member["before"], backup)
    return record


def _journal(model: Path, record: Path) -> list[dict[str, Any]]:
    identity = _identity(record)
    _require(identity is not None, record)
    checksum, _, data = _read(record, identity).partition(b"\n")
    _require(checksum == hashlib.sha256(data).hexdigest().encode(), record)
    binding, members = json.loads(data)
    _require(binding == _binding(model, record) and len(members) == 2, record)
    for member in members:
        _require(_STAGE.fullmatch(member["stage"]) is not None, record)
        _require(isinstance(member["after"], list) and len(member["after"]) == 3, record)
    return members


def _cleanup(model: Path, members: list[dict[str, Any]], identity: tuple[int, int]) -> None:
    for path, member in zip(_members(model), members, strict=True):
        for private, expected in (
            (_backup(path), member["before"]),
            (path.with_name(member["stage"]), member["after"]),
        ):
            signature = _signature(private)
            if signature is not None:
                _require(signature == expected, private)
                private.unlink()
    # Leave the completion link until last, including if cleanup itself is interrupted.
    for suffix in ("pending", "complete"):
        path = _private(model, suffix)
        if _identity(path) is not None:
            _require(_identity(path) == identity, path)
            path.unlink()


def _recover(model: Path) -> None:
    pending, complete = _private(model, "pending"), _private(model, "complete")
    try:
        started, finished = _identity(pending), _identity(complete)
        identity = finished or started
        if identity is None:
            return
        _require(not finished or not started or started == finished, complete)
        members = _journal(model, complete if finished else pending)
        for path, member in zip(_members(model), members, strict=True):
            current = _signature(path)
            if not finished and current == member["before"]:
                continue  # Not yet published or already rolled back.
            _require(current == member["after"], path)
            if not finished:
                if member["before"] is None:
                    path.unlink()
                else:
                    backup = _backup(path)
                    _require(_signature(backup) == member["before"], backup)
                    os.replace(backup, path)
        _cleanup(model, members, identity)
    except (OSError, ValueError, TypeError, KeyError) as exc:
        raise ValueError(
            f"Cannot recover template {model}: {exc}. Close open files and check permissions. "
            f"Preserve {pending} and its backups for manual recovery if the problem persists."
        ) from exc


@contextmanager
def template_guard(model: Path, *, reading: bool = False) -> Iterator[None]:
    """Serialize cooperating readers/writers by name; process death releases the lock."""
    lock = _private(model, "lock")
    try:
        try:
            fd = os.open(lock, os.O_RDWR | os.O_CREAT | os.O_EXCL, 0o600)
        except FileExistsError:
            _identity(lock)  # Reject links and nonregular entries before opening.
            fd = os.open(lock, os.O_RDWR | _NOFOLLOW)
    except OSError as exc:
        if not reading or exc.errno not in {errno.EACCES, errno.EPERM, errno.EROFS}:
            raise

        def snapshot():
            if any(_identity(_private(model, name)) for name in ("pending", "complete")):
                raise ValueError(f"Cannot recover template {model}; check directory permissions.")
            return tuple(_identity(path) for path in _members(model))

        before = snapshot()
        yield
        if snapshot() != before:
            raise ValueError(f"Template changed while reading {model}; reload it.") from None
        return
    try:
        item = os.fstat(fd)
        _require(item.st_nlink == 1 and item.st_size == 0, lock)
        if os.name == "nt":
            import msvcrt

            msvcrt.locking(fd, msvcrt.LK_LOCK, 1)
        else:
            import fcntl

            fcntl.flock(fd, fcntl.LOCK_EX)
        _require(_identity(lock) == (item.st_dev, item.st_ino), lock)
        _recover(model)
        yield
    finally:
        os.close(fd)


def publish_template(metadata: Output, model: Output) -> None:
    """Commit both members, or roll back before releasing the lock."""
    with template_guard(model.path):
        try:
            record = _prepare(model.path, [metadata, model])
            metadata.publish()
            model.publish()
            os.link(record, _private(model.path, "complete"), follow_symlinks=False)
        finally:
            _recover(model.path)

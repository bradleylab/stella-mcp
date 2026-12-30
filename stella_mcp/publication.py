"""Stage output beside its destination; publish only after the caller accepts the result."""

from __future__ import annotations

import io
import os
import stat
import tempfile
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from contextvars import ContextVar
from pathlib import Path
from typing import BinaryIO, TextIO

_BUILTINS = Path(__file__).resolve().parent / "builtin_templates"


def _identity(path: Path):
    try:
        item = path.lstat()
    except FileNotFoundError:
        return None
    if not stat.S_ISREG(item.st_mode) or (
        getattr(item, "st_file_attributes", 0) & stat.FILE_ATTRIBUTE_REPARSE_POINT
    ):
        raise ValueError(f"Refusing non-regular output {path}; choose a new path")
    return item.st_dev, item.st_ino


class Output:
    """One reserved private file. The public name is never opened for writing."""

    def __init__(self, path: Path, overwrite: bool, *, protected: str | None = None):
        if not isinstance(overwrite, bool):
            raise ValueError("overwrite must be a boolean")
        self.requested = path.absolute()
        directory = self.requested.parent.resolve(strict=True)
        self.path = directory / path.name
        self.parent_id = directory.stat()
        self.protected = Path(protected) if protected else None
        self.input_identity = self.protected.stat() if self.protected else None
        if directory == _BUILTINS or _BUILTINS in directory.parents:
            raise ValueError(f"Cannot modify built-in templates at {self.path}")
        self.original = _identity(self.path)
        self.existed = self.original is not None
        if self.existed and not overwrite:
            raise ValueError(f"Output already exists: {self.path}; choose a new path")
        self.check()
        if not os.access(directory, os.W_OK):
            raise ValueError(f"Output directory is not writable: {self.path}")
        self.stage: Path
        self.stage_id: tuple[int, int] | None = None

    def check(self) -> None:
        parent = self.requested.parent.resolve(strict=True)
        if parent != self.path.parent or not os.path.samestat(parent.stat(), self.parent_id):
            raise ValueError(f"Parent directory changed for {self.path}; choose a new path")
        identity = _identity(self.path)
        if identity != self.original:
            raise ValueError(f"Destination changed: {self.path}; choose a new path")
        if identity is not None:
            if self.protected and (
                self.path.samefile(self.protected)
                or os.path.samestat(self.path.stat(), self.input_identity)
            ):
                raise ValueError(f"Refusing to replace calibration observations at {self.path}")
            if not os.access(self.path, os.W_OK) or not self.path.stat().st_mode & 0o222:
                raise ValueError(f"Output is not writable: {self.path}")

    @contextmanager
    def open_text(self) -> Iterator[TextIO]:
        with self.open_binary() as stream:
            text = io.TextIOWrapper(stream, encoding="utf-8", newline="")
            try:
                yield text
            finally:
                text.detach()

    @contextmanager
    def open_binary(self) -> Iterator[BinaryIO]:
        self.check()
        fd, name = tempfile.mkstemp(dir=self.path.parent, prefix=".stella-")
        self.stage = Path(name)
        with os.fdopen(fd, "wb") as stream:
            item = os.fstat(fd)
            self.stage_id = item.st_dev, item.st_ino
            if _identity(self.stage) != self.stage_id or item.st_nlink != 1:
                raise ValueError(f"Staging file changed for {self.path}")
            yield stream
            stream.flush()
            os.fsync(fd)

    def publish(self) -> None:
        self.check()
        if self.stage_id is None or _identity(self.stage) != self.stage_id:
            raise ValueError(f"Staging file changed for {self.path}")
        if self.existed:
            if os.name == "posix":
                previous = self.path.lstat()
                fd = os.open(self.stage, os.O_RDONLY | getattr(os, "O_NOFOLLOW", 0))
                try:
                    staged = os.fstat(fd)
                    if (staged.st_dev, staged.st_ino) != self.stage_id or staged.st_nlink != 1:
                        raise ValueError(f"Staging file changed for {self.path}")
                    if (staged.st_uid, staged.st_gid) == (previous.st_uid, previous.st_gid):
                        os.fchmod(fd, previous.st_mode & 0o777)
                finally:
                    os.close(fd)
            os.replace(self.stage, self.path)
        else:
            try:
                os.link(self.stage, self.path)
            except FileExistsError as exc:
                raise ValueError(f"Output already exists: {self.path}; choose a new path") from exc
            except OSError as exc:
                raise OSError(
                    f"Cannot publish {self.path}: {exc}. Choose a writable location "
                    "that supports hard links."
                ) from exc

    def cleanup(self) -> None:
        if self.stage_id is not None and _identity(self.stage) == self.stage_id:
            self.stage.unlink(missing_ok=True)


class Publication:
    """A single tool may publish one output set (possibly a template pair)."""

    def __init__(self):
        self.outputs: list[Output] = []
        self.commit: Callable[[], None] | None = None

    def describe(self) -> list[dict[str, str]]:
        return [{"path": str(o.path), "action": "replaced" if o.existed else "created"}
                for o in self.outputs]


_pending: ContextVar[Publication | None] = ContextVar("pending_output", default=None)


@contextmanager
def publication() -> Iterator[Publication]:
    batch = Publication()
    token = _pending.set(batch)
    try:
        yield batch
    finally:
        _pending.reset(token)
        for output in batch.outputs:
            output.cleanup()


def defer_publication(outputs: list[Output], commit: Callable[[], None]) -> None:
    batch = _pending.get()
    if batch is None:
        try:
            commit()
        finally:
            for output in outputs:
                output.cleanup()
    else:
        if batch.commit:
            raise RuntimeError("Multiple output sets in one tool call")
        batch.outputs, batch.commit = outputs, commit


@contextmanager
def staged_output(path: str | Path | None, overwrite: bool, *,
                  protected: str | None = None,
                  before_publish: Callable[[], None] | None = None) -> Iterator[Output | None]:
    if not isinstance(overwrite, bool):
        raise ValueError("overwrite must be a boolean")
    if path is None:
        yield None
        return
    if not isinstance(path, (str, Path)) or not str(path).strip():
        raise ValueError("Output path must be a non-empty string")
    output = Output(Path(path), overwrite, protected=protected)
    try:
        yield output
        def commit():
            if before_publish:
                before_publish()
            output.publish()

        defer_publication([output], commit)
    except BaseException:
        output.cleanup()
        raise

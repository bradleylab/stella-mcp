"""Output safety at staging, validation and publication boundaries."""

import os
from concurrent.futures import ThreadPoolExecutor
from threading import Barrier

import pytest

from stella_mcp.publication import publication, staged_output


def test_two_creates_cannot_overwrite(tmp_path):
    path = tmp_path / "new.stmx"
    ready = Barrier(2, timeout=10)

    def create(label):
        try:
            with staged_output(path, False) as output:
                with output.open_text() as stream:
                    stream.write(label)
                ready.wait()
        except ValueError as exc:
            assert str(path) in str(exc)
            return None
        return label

    with ThreadPoolExecutor(max_workers=2) as pool:
        winners = list(pool.map(create, ("one", "two")))
    assert winners.count(None) == 1
    assert [w for w in winners if w] == [path.read_text()]
    assert list(tmp_path.iterdir()) == [path]


def _link(link, path):
    try:
        link.symlink_to(path, target_is_directory=path.is_dir())
    except OSError:
        if os.name == "nt":
            pytest.skip("Windows symlink privilege not available")
        raise


def test_stable_linked_parent_but_not_a_substituted_one(tmp_path):
    old, new, link = [tmp_path / name for name in ("old", "new", "here")]
    old.mkdir()
    new.mkdir()
    _link(link, old)
    path = link / "model.stmx"
    with staged_output(path, False) as output:
        with output.open_text() as stream:
            stream.write("first")
    with pytest.raises(ValueError, match="changed"):
        with staged_output(path, True):
            link.unlink()
            _link(link, new)
    assert (old / path.name).read_text() == "first"
    assert not list(new.iterdir())


def test_non_regular_and_unwritable_targets(tmp_path):
    dest = tmp_path / "dest"
    dest.write_text("old")
    dest.chmod(0o444)
    try:
        for target in (tmp_path, dest):
            with pytest.raises(ValueError):
                with staged_output(target, True):
                    pytest.fail("invalid destination")
    finally:
        dest.chmod(0o600)
    leaf = tmp_path / "alias"
    _link(leaf, dest)
    for overwrite in (False, True):
        with pytest.raises(ValueError):
            with staged_output(leaf, overwrite):
                pytest.fail("symlink destination")
    assert dest.read_text() == "old"


def test_other_writer_between_check_and_commit(tmp_path):
    path = tmp_path / "new"
    with publication() as batch:
        with staged_output(path, False):
            path.write_text("other")
        with pytest.raises(ValueError, match="changed"):
            batch.commit()
    assert path.read_text() == "other"
    assert list(tmp_path.iterdir()) == [path]


def test_abandoned_staging_never_publishes(tmp_path):
    path = tmp_path / "new"
    with publication():
        with staged_output(path, False) as output:
            with output.open_text() as stream:
                stream.write("not authorized")
    assert not list(tmp_path.iterdir())


@pytest.mark.skipif(os.name == "nt", reason="POSIX mode bits")
def test_replacement_preserves_access_mode(tmp_path):
    path = tmp_path / "shared.csv"
    path.write_text("old")
    path.chmod(0o640)
    with staged_output(path, True) as output:
        with output.open_text() as stream:
            stream.write("updated")
    assert path.stat().st_mode & 0o777 == 0o640


def test_missing_link_support_leaves_no_partial_file(tmp_path, monkeypatch):
    import errno

    def unsupported(*args, **kwargs):
        raise OSError(errno.ENOTSUP, "Unsupported")

    monkeypatch.setattr(os, "link", unsupported)
    path = tmp_path / "new.csv"
    with pytest.raises(OSError, match="hard links"):
        with staged_output(path, False) as output:
            assert not list(tmp_path.iterdir())
            with output.open_text() as stream:
                stream.write("data")
    assert not list(tmp_path.iterdir())

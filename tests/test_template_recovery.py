"""Template publication must survive process death, not just a Python exception."""

import os
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from threading import Barrier

import pytest

from stella_mcp import templates
from stella_mcp.publication import Output, publication
from stella_mcp.template_recovery import template_guard
from stella_mcp.templates import list_templates, load_template_model, save_user_template
from stella_mcp.xmile import StellaModel


@pytest.fixture
def pair(monkeypatch, tmp_path):
    monkeypatch.setenv("STELLA_MCP_TEMPLATE_DIR", str(tmp_path))
    return tmp_path / "demo.stmx", tmp_path / "demo.meta.json"


def test_sidecar_alone_prevents_create_before_export(pair, monkeypatch):
    model, metadata = pair
    metadata.write_bytes(b"existing")
    monkeypatch.setattr(StellaModel, "to_xml", lambda *a, **kw: pytest.fail("exported"))
    with pytest.raises((ValueError, OSError)) as error:
        save_user_template("Demo", StellaModel("replacement"))
    assert str(metadata.resolve()) in str(error.value)
    assert not model.exists()
    assert metadata.read_bytes() == b"existing"


@pytest.mark.parametrize("overwrite", [False, True])
def test_cannot_write_through_builtin_alias(pair, monkeypatch, overwrite):
    builtin = pair[0].parent
    monkeypatch.setattr(templates, "builtin_template_dir", lambda: builtin)
    alias = builtin / "alias"
    _link(alias, builtin)
    monkeypatch.setenv("STELLA_MCP_TEMPLATE_DIR", str(alias))
    with pytest.raises((ValueError, OSError), match="built-in"):
        save_user_template("demo", StellaModel("replacement"), overwrite=overwrite)
    assert list(builtin.iterdir()) == [alias]


def _link(path, target):
    try:
        path.symlink_to(target, target_is_directory=target.is_dir())
    except OSError as exc:
        if os.name == "nt" and exc.winerror == 1314:
            pytest.skip("Symlinks require Windows developer mode")
        raise


@pytest.mark.parametrize("member", [0, 1])
def test_refuse_symlink_member(pair, member):
    other = pair[0].parent / "other"
    other.write_bytes(b"other")
    _link(pair[member], other)
    with pytest.raises((ValueError, OSError)):
        save_user_template("demo", StellaModel("replacement"), overwrite=True)
    assert pair[member].is_symlink()
    assert other.read_bytes() == b"other"
    assert not pair[1 - member].exists()


def test_competing_writers_preflight_together(pair, monkeypatch):
    both_staging = Barrier(2, timeout=10)
    export = StellaModel.to_xml

    def stage(self, **kwargs):
        both_staging.wait()
        return export(self, **kwargs)

    monkeypatch.setattr(StellaModel, "to_xml", stage)

    def create(name):
        try:
            return save_user_template("demo", StellaModel(name), description=name).title
        except (ValueError, OSError):
            return None

    with ThreadPoolExecutor(max_workers=2) as pool:
        winners = list(pool.map(create, ("first", "second")))
    assert winners.count(None) == 1
    info, model = load_template_model("demo")
    assert info.description == info.title == model.name == next(filter(None, winners))


def _interrupt(after):
    # Real child exit bypasses both exception handlers and context manager cleanup.
    code = """
import os
import sys
from stella_mcp import template_recovery as recovery
from stella_mcp.publication import Output
from stella_mcp.templates import save_user_template
from stella_mcp.xmile import StellaModel

publish = Output.publish
def stop_after(self):
    publish(self)
    if self.path.name == sys.argv[1]:
        os._exit(73)

Output.publish = stop_after
if sys.argv[1] == "complete":
    recovery._cleanup = lambda *args, **kwargs: os._exit(73)
save_user_template("demo", StellaModel("new"), description="new", overwrite=True)
"""
    child = subprocess.run([sys.executable, "-c", code, after], timeout=30)
    assert child.returncode == 73


def _snapshot(pair):
    return [p.read_bytes() if p.exists() else None for p in pair]


@pytest.mark.parametrize("existing", [(), (0,), (1,), (0, 1)])
def test_restart_after_sidecar_restores_exact_previous_state(pair, existing):
    for index in existing:
        pair[index].write_bytes(b"old " + bytes([index]))
    before = _snapshot(pair)
    _interrupt("demo.meta.json")
    assert _snapshot(pair)[0] == before[0]
    assert b"new" in pair[1].read_bytes()
    listed = list_templates(source="user")
    assert len(listed) == int(0 in existing)
    assert _snapshot(pair) == before
    assert _artifacts(pair) == set()


def _artifacts(pair):
    return {p for p in pair[0].parent.iterdir() if p not in pair and p.suffix != ".lock"}


@pytest.mark.parametrize("after", ["demo.stmx", "complete"])
def test_completion_marker_controls_restart(pair, after):
    save_user_template("demo", StellaModel("old"), description="old")
    _interrupt(after)
    assert b"new" in pair[1].read_bytes()
    expected = "new" if after == "complete" else "old"
    assert expected in templates.read_template_xml("demo")
    info, model = load_template_model("demo")
    assert info.description == model.name == expected
    assert _artifacts(pair) == set()


def test_resave_recovers_before_preflight(pair):
    _interrupt("demo.meta.json")
    save_user_template("demo", StellaModel("replacement"))
    assert load_template_model("demo")[1].name == "replacement"
    assert _artifacts(pair) == set()


def test_recovery_can_itself_be_interrupted(pair, monkeypatch):
    save_user_template("demo", StellaModel("old"))
    before = _snapshot(pair)
    _interrupt("demo.stmx")
    replace = os.replace
    count = 0

    def fail_second_restore(source, dest):
        nonlocal count
        if Path(dest) in pair:
            count += 1
            if count == 2:
                raise PermissionError("locked")
        return replace(source, dest)

    with monkeypatch.context() as patch:
        patch.setattr(os, "replace", fail_second_restore)
        with pytest.raises((OSError, ValueError), match="recover"):
            load_template_model("demo")
        assert count == 2
    assert load_template_model("demo")[1].name == "old"
    assert _snapshot(pair) == before
    assert _artifacts(pair) == set()


def test_never_restore_over_another_writer(pair):
    _interrupt("demo.meta.json")
    pair[1].write_bytes(b"external edit")
    for operation in (
        list_templates,
        lambda: load_template_model("demo"),
        lambda: templates.read_template_xml("demo"),
        lambda: save_user_template("demo", StellaModel("replacement"), overwrite=True),
    ):
        with pytest.raises((OSError, ValueError), match="recover") as error:
            operation()
        assert str(pair[0].parent.resolve()) in str(error.value)
        assert _snapshot(pair) == [None, b"external edit"]


@pytest.mark.parametrize("private", ["pending", "complete", "meta.json.backup"])
def test_never_trust_substituted_recovery_files(pair, private):
    save_user_template("demo", StellaModel("old"))
    _interrupt("complete" if private == "complete" else "demo.meta.json")
    other = pair[0].parent / "unrelated"
    other.write_bytes(b"unrelated")
    target = other.with_name(f".stella-demo.{private}")
    target.unlink()
    _link(target, other)
    before = _snapshot(pair)
    with pytest.raises(ValueError, match="recover"):
        list_templates(source="user")
    assert target.is_symlink()
    assert _snapshot(pair) == before
    assert other.read_bytes() == b"unrelated"


def test_unrelated_hard_link_lock_is_not_modified(pair):
    other = pair[0].parent / "unrelated"
    other.write_bytes(b"unrelated")
    lock = other.with_name(".stella-demo.lock")
    os.link(other, lock)
    with pytest.raises(ValueError, match="ownership"):
        save_user_template("demo", StellaModel("new"))
    assert other.read_bytes() == b"unrelated"
    assert lock.samefile(other)
    assert _snapshot(pair) == [None, None]


def test_discard_staged_pair_without_publishing(pair):
    with publication() as pending:
        info = save_user_template("demo", StellaModel("new"), description="staged")
        assert info.path == pair[0].resolve()
        assert info.description == "staged"
        assert [o.path for o in pending.outputs] == [p.resolve() for p in reversed(pair)]
        assert _snapshot(pair) == [None, None]
        assert len(_artifacts(pair)) == 2
    assert _snapshot(pair) == [None, None]
    assert _artifacts(pair) == set()


def test_lock_is_exclusive_across_processes(pair):
    code = """
import os
import sys
with open(sys.argv[1], "r+b") as lock:
    try:
        if os.name == "nt":
            import msvcrt
            msvcrt.locking(lock.fileno(), msvcrt.LK_NBLCK, 1)
        else:
            import fcntl
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except (BlockingIOError, PermissionError):
        sys.exit(73)
"""
    args = [sys.executable, "-c", code, str(pair[0].parent / ".stella-demo.lock")]
    with template_guard(pair[0]):
        assert subprocess.run(args, timeout=10).returncode == 73
    assert subprocess.run(args, timeout=10).returncode == 0


def test_linked_parent_must_remain_stable(pair, monkeypatch):
    alias = pair[0].parent / "alias"
    _link(alias, pair[0].parent)
    monkeypatch.setenv("STELLA_MCP_TEMPLATE_DIR", str(alias))
    save_user_template("demo", StellaModel("old"))
    before = _snapshot(pair)
    elsewhere = pair[0].parent / "elsewhere"
    elsewhere.mkdir()
    with publication() as pending:
        save_user_template("demo", StellaModel("new"), overwrite=True)
        alias.unlink()
        _link(alias, elsewhere)
        with pytest.raises(ValueError, match="changed"):
            pending.commit()
    assert _snapshot(pair) == before
    assert not list(elsewhere.iterdir())
    assert _artifacts(pair) == {alias, elsewhere}


def test_two_names_with_common_prefix_do_not_share_backups(pair, monkeypatch):
    for name in ("demo", "demo.meta"):
        save_user_template(name, StellaModel("old"))
    publish = Output.publish

    def write_nested_name(self):
        if self.path.name == "demo.meta.json":
            save_user_template("demo.meta", StellaModel("other"), overwrite=True)
        return publish(self)

    monkeypatch.setattr(Output, "publish", write_nested_name)
    save_user_template("demo", StellaModel("replacement"), overwrite=True)
    assert load_template_model("demo")[1].name == "replacement"
    assert load_template_model("demo.meta")[1].name == "other"


def test_failed_commit_preserves_competing_model(pair, monkeypatch):
    publish = Output.publish

    def external_file(self):
        if self.path.name == "demo.stmx":
            pair[0].write_bytes(b"competing")
        return publish(self)

    monkeypatch.setattr(Output, "publish", external_file)
    with pytest.raises(ValueError, match="recover"):
        save_user_template("demo", StellaModel("new"))
    assert _snapshot(pair) == [b"competing", None]


@pytest.mark.skipif(os.name != "nt", reason="Windows denies replacement of open files")
def test_locked_model_restores_sidecar_windows(pair):
    save_user_template("demo", StellaModel("old"))
    before = _snapshot(pair)
    with pair[0].open("rb"), pytest.raises((OSError, ValueError)):
        save_user_template("demo", StellaModel("new"), overwrite=True)
    assert _snapshot(pair) == before
    assert _artifacts(pair) == set()


def test_read_only_directory_without_a_lock_can_be_read_unless_recovery_pending(pair, monkeypatch):
    pair[0].write_text(StellaModel("ReadOnly").to_xml())
    original = os.open

    def read_only(path, flags, *args, **kwargs):
        if str(path).endswith(".lock"):
            raise PermissionError(13, "read only")
        return original(path, flags, *args, **kwargs)

    monkeypatch.setattr(os, "open", read_only)
    assert list_templates(source="user")[0].name == "demo"
    assert load_template_model("demo")[1].name == "ReadOnly"
    assert not _artifacts(pair)
    pair[0].with_name(".stella-demo.pending").write_text("pending")
    with pytest.raises(ValueError, match="recover"):
        list_templates(source="user")

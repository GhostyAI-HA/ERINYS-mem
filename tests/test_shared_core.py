"""公開版と内蔵版で同じ入力を検証する。"""
from types import SimpleNamespace

import pytest

from erinys_memory import _sqlite
from erinys_memory.access import AccessDeniedError, Capability, RequestContext, authorize_record
from erinys_memory.config import ErinysConfig


def test_driver_fallback(monkeypatch):
    import sys

    probe = SimpleNamespace(close=lambda: None)
    monkeypatch.setattr(_sqlite._stdlib_sqlite3, "connect", lambda _: probe)
    monkeypatch.setitem(sys.modules, "pysqlite3", None)
    assert _sqlite._select_sqlite3() is _sqlite._stdlib_sqlite3
    with pytest.raises(RuntimeError, match="pysqlite3"):
        _sqlite.load_sqlite_vec(probe)
    alternate = SimpleNamespace()
    monkeypatch.setitem(sys.modules, "pysqlite3", SimpleNamespace(dbapi2=alternate))
    monkeypatch.setitem(sys.modules, "pysqlite3.dbapi2", alternate)
    assert _sqlite._select_sqlite3() is alternate


def test_extension_disabled_after_failure(monkeypatch):
    import sqlite_vec

    flags = []
    probe = SimpleNamespace(enable_load_extension=flags.append)

    def fail(_):
        raise RuntimeError("load error")

    monkeypatch.setattr(sqlite_vec, "load", fail)
    with pytest.raises(RuntimeError, match="load error"):
        _sqlite.load_sqlite_vec(probe)
    assert flags == [True, False]


def test_read_only_project(monkeypatch):
    monkeypatch.setenv("ERINYS_CAPABILITIES", "read")
    monkeypatch.setenv("ERINYS_ALLOWED_PROJECTS", "alpha")
    monkeypatch.setenv("ERINYS_ALLOWED_SCOPES", "project,global")
    context = RequestContext.from_config(ErinysConfig())
    row = {"project": "alpha", "scope": "project"}
    assert str(Capability.READ) == "read"
    authorize_record(context, row, Capability.READ)
    for operation in (Capability.WRITE, Capability.DELETE, Capability.EXPORT):
        with pytest.raises(AccessDeniedError):
            authorize_record(context, row, operation)
    for denied in (dict(row, project="beta"), dict(row, scope="global")):
        with pytest.raises(AccessDeniedError):
            authorize_record(context, denied, Capability.READ)


@pytest.fixture
def isolated_server(monkeypatch):
    from erinys_memory import server
    from erinys_memory.db import init_db

    db = init_db(ErinysConfig(db_path=":memory:", db_backup_on_init=False))
    monkeypatch.setattr(server, "_db", lambda: db)
    try:
        yield server
    finally:
        db.close()


def test_write_only_responses(monkeypatch, isolated_server):
    server = isolated_server
    original = server.erinys_save("original", "private text", project="alpha")
    key = original["data"]["id"]
    context = server._request_context().model_copy(update={"capabilities": frozenset({Capability.WRITE})})
    monkeypatch.setattr(server, "_request_context", lambda: context)
    for result in (server.erinys_update(key, title="changed"), server.erinys_reinforce(key)):
        assert result["ok"], result
        assert result["data"]["observation"] == {"id": key}
    assert not server.erinys_get(key)["ok"]

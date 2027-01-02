"""公開版の操作権限・案件境界の回帰テスト。"""

import inspect

import pytest

from erinys_memory import server
from erinys_memory.config import ErinysConfig


def _assert_denied(result):
    assert not result["ok"]
    assert result["error"]["code"] == "POLICY_DENIED"


def _save(project, scope="project"):
    result = server.erinys_save(project, "shared needle", project=project, scope=scope)
    assert result["ok"], result
    return result["data"]["id"]


@pytest.mark.parametrize("name", sorted(n for n in vars(server) if n.startswith("erinys_")))
def test_empty_capabilities_deny_every_tool(name, monkeypatch):
    monkeypatch.setenv("ERINYS_CAPABILITIES", "")
    monkeypatch.setattr(server, "_CONFIG", ErinysConfig(db_path=":memory:"))
    tool = getattr(server, name)
    required = {k: None for k, p in inspect.signature(tool).parameters.items() if p.default is p.empty}
    _assert_denied(tool(**required))


def test_caller_cannot_expand_host_scope_or_projects(monkeypatch):
    local = _save("A")
    _save("B")
    _save("A", "personal")
    monkeypatch.setenv("ERINYS_ALLOWED_PROJECTS", "A")
    monkeypatch.setenv("ERINYS_ALLOWED_SCOPES", "project")
    args = {"allowed_projects": ["A", "B"], "allowed_scopes": ["project", "personal"]}
    rows = server.erinys_search("shared needle", **args)["data"]["results"]
    assert [r["id"] for r in rows] == [local]
    _assert_denied(server.erinys_save("new", "content", project="B", **args))
    _assert_denied(server.erinys_save("new", "content", project="A", scope="personal", **args))


def test_direct_ids_and_batch_are_checked_before_mutation(monkeypatch, db):
    local, other = _save("A"), _save("B")
    monkeypatch.setenv("ERINYS_ALLOWED_PROJECTS", "A")
    assert server.erinys_get(local)["ok"]
    _assert_denied(server.erinys_get(other))
    _assert_denied(server.erinys_update(local, project="B"))
    _assert_denied(server.erinys_update(other, project="A"))
    _assert_denied(server.erinys_delete(other))
    _assert_denied(server.erinys_link(local, other, "relates_to"))
    _assert_denied(server.erinys_forget(other))
    _assert_denied(server.erinys_backup())
    _assert_denied(server.erinys_batch_save([
        {"title": "new", "content": "body", "project": p} for p in ("A", "B")
    ]))
    assert [r[0] for r in db.execute("SELECT project FROM observations ORDER BY id")] == ["A", "B"]


def test_read_capability_excludes_global_and_mutations(monkeypatch):
    local, shared = _save("A"), _save("A", "global")
    monkeypatch.setattr(server._CONFIG, "access_capabilities", ("read",))
    assert server.erinys_get(local)["ok"]
    _assert_denied(server.erinys_get(shared))
    _assert_denied(server.erinys_export("A"))
    _assert_denied(server.erinys_delete(local))
    _assert_denied(server.erinys_save("new", "body", project="A"))
    assert [r["id"] for r in server.erinys_recall()["data"]["observations"]] == [local]
    monkeypatch.setattr(server._CONFIG, "access_capabilities", ("read", "global_read"))
    assert server.erinys_get(shared)["ok"]

"""検索から訂正先へ移る際にも可視条件を保つ。"""
import json

import pytest

from erinys_memory import server


@pytest.mark.parametrize("change, expected", [
    ("title = 'new'", 2),
    ("project = 'hidden'", 1),
    ("scope = 'global'", 1),
    ("valid_until = '2024-03-03'", 1),
    ("is_anti_pattern = 1", 1),
    ("metadata = json_set(metadata, '$.group', 'other')", 1),
    ("metadata = json_set(metadata, '$.admission_status', 'pending')", 1),
])
def test_evidence_correction(db, monkeypatch, change, expected):
    for key, context in [(1, "Paris Design"), (2, "Paris はArtの方")]:
        db.execute(
            "INSERT INTO observations(id, title, project, content, metadata, created_at, valid_from) "
            "VALUES (?, 'sample', 'demo', ?, ?, ?, '2024-02-01')",
            (key, f"Context:\n- {context}\n\nOptions:\n- none\n\nDecision:\n- Not observed",
             json.dumps({"schema": "ha-memory-receipt-v1", "session_id": "demo", "group": "test"}),
             f"2024-03-01 10:0{key}:00"),
        )
    db.execute(f"UPDATE observations SET {change} WHERE id=2")
    old = dict(db.execute("SELECT * FROM observations WHERE id=1").fetchone())
    monkeypatch.setattr(server, "rrf_hybrid_search", lambda *args, **kwargs: [old])
    result = server._search_results("Paris Design", "demo", 1, False, False, {"group": "test"}, "evidence")
    assert [row["id"] for row in result] == [expected]

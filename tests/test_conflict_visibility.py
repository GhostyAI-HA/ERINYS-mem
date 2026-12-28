"""矛盾検出では同時点で利用可能な記憶だけを比較する。"""

from erinys_memory._sqlite import sqlite3

import pytest

from erinys_memory import temporal
from erinys_memory.config import ErinysConfig
from erinys_memory.embedding import serialize_f32

DIMENSION = 384
SOURCE = 1
CANDIDATE = 2


@pytest.mark.parametrize("target", [SOURCE, CANDIDATE])
@pytest.mark.parametrize(
    "state",
    [
        "valid_until = '2021-01-01'",
        "valid_from = '2100-01-01'",
        "superseded_by = 3",
        "metadata = '{\"admission_status\":\"pending\"}'",
        "metadata = '{\"memory_safety\":{\"admission_verdict\":\"quarantine\"}}'",
        "project = 'other'",
        "scope = 'global'",
        None,
    ],
)
def test_conflicts_only_between_current_records(
    backfill_db: tuple[sqlite3.Connection, ErinysConfig],
    monkeypatch: pytest.MonkeyPatch,
    target: int,
    state: str | None,
) -> None:
    db, _ = backfill_db
    for key, value in [(SOURCE, "enabled"), (CANDIDATE, "disabled"), (3, "enabled")]:
        db.execute(
            "INSERT INTO observations(id, title, content, valid_from, project) "
            "VALUES (?, 'cache policy', ?, '2020-01-01', 'demo')",
            (key, value),
        )
        db.execute(
            "INSERT INTO vec_observations(rowid, embedding) VALUES (?, ?)",
            (key, serialize_f32([1.0] * DIMENSION)),
        )
    if state:
        db.execute(f"UPDATE observations SET {state} WHERE id = ?", (target,))
    monkeypatch.setattr(temporal, "_nearest_ids", lambda *_: [CANDIDATE])
    hits = temporal.conflict_check(db, SOURCE)
    assert [hit["observation"]["id"] for hit in hits] == ([] if state else [CANDIDATE])

"""Experience layer: 使用と成果の台帳、導出される tier、検索・剪定・忘却への接続。"""

from __future__ import annotations

from datetime import datetime, timedelta, timezone

import pytest

from erinys_memory import server
from erinys_memory.experience import (
    apply_experience_boost,
    experience_stats,
    experience_tier,
    record_outcome,
    record_uses,
    wilson_lower_bound,
)

VERIFIER = ["pytest:run-1"]


def add_obs(db, title: str, created_at: datetime | None = None) -> int:
    stamp = created_at or datetime.now(timezone.utc)
    cursor = db.execute(
        "INSERT INTO observations(title, content, type, project, created_at) "
        "VALUES (?, ?, 'decision', 'proj', ?)",
        [title, f"{title} content", stamp],
    )
    db.commit()
    return int(cursor.lastrowid)


def win(db, obs_id: int, task: str, status: str = "POSITIVE") -> None:
    record_uses(db, [obs_id], task, "followed it")
    record_outcome(db, task, status, VERIFIER, {obs_id: 0.9})


@pytest.fixture
def live(db, monkeypatch):
    monkeypatch.setattr(server, "_db", lambda: db)
    return db


def test_use_then_outcome_credits_only_attributed_memory(db):
    cause, bystander = add_obs(db, "cause"), add_obs(db, "bystander")
    record_uses(db, [cause, bystander], "task-1", "picked the migration path")
    result = record_outcome(db, "task-1", "positive", VERIFIER, {cause: 0.9})
    assert result["credited"] == [cause]
    stats = experience_stats(db)
    assert (stats[cause]["wins"], stats[cause]["tier"]) == (1, "tested")
    assert (stats[bystander]["wins"], stats[bystander]["tier"]) == (0, "untested")


@pytest.mark.parametrize(
    ("verified_by", "confidence"),
    [([], 0.95), (["  "], 0.95), (VERIFIER, 0.69)],
)
def test_outcome_without_verifier_or_confidence_earns_nothing(db, verified_by, confidence):
    obs = add_obs(db, "claimed")
    record_uses(db, [obs], "task-1", "used")
    result = record_outcome(db, "task-1", "POSITIVE", verified_by, {obs: confidence})
    assert result["credited"] == []
    assert experience_stats(db)[obs]["wins"] == 0


def test_outcome_without_attributions_stays_unresolved(db):
    obs = add_obs(db, "unattributed")
    record_uses(db, [obs], "task-1", "used")
    record_outcome(db, "task-1", "POSITIVE", VERIFIER)
    row = db.execute("SELECT attribution_status FROM memory_uses").fetchone()
    assert row["attribution_status"] == "UNRESOLVED"
    assert experience_stats(db)[obs]["wins"] == 0


def test_uses_close_after_outcome_and_outcome_is_single(db):
    first, late = add_obs(db, "first"), add_obs(db, "late")
    record_uses(db, [first], "task-1", "used")
    record_outcome(db, "task-1", "POSITIVE", VERIFIER, {first: 0.9})
    with pytest.raises(ValueError, match="uses are closed"):
        record_uses(db, [late], "task-1", "claimed after the fact")
    with pytest.raises(ValueError, match="already recorded"):
        record_outcome(db, "task-1", "NEGATIVE", VERIFIER, {first: 0.9})
    assert experience_stats(db)[first]["wins"] == 1


def test_outcome_rejects_unknown_task_and_foreign_attribution(db):
    used, other = add_obs(db, "used"), add_obs(db, "other")
    with pytest.raises(LookupError):
        record_outcome(db, "never-declared", "POSITIVE", VERIFIER)
    record_uses(db, [used], "task-1", "used")
    with pytest.raises(ValueError, match="not used in this task"):
        record_outcome(db, "task-1", "POSITIVE", VERIFIER, {other: 0.9})
    with pytest.raises(ValueError):
        record_outcome(db, "task-1", "GREAT", VERIFIER)
    assert db.execute("SELECT outcome_at FROM memory_uses").fetchone()[0] is None


def test_use_validates_inputs_and_dedupes(db):
    obs = add_obs(db, "a")
    with pytest.raises(LookupError):
        record_uses(db, [obs, 99999], "task-1", "used")
    with pytest.raises(ValueError):
        record_uses(db, [], "task-1", "used")
    with pytest.raises(ValueError):
        record_uses(db, [obs], " ", "used")
    record_uses(db, [obs, obs], "task-1", "used")
    again = record_uses(db, [obs], "task-1", "used")
    assert again == {"task_key": "task-1", "recorded": [], "already_recorded": [obs]}
    assert db.execute("SELECT COUNT(*) FROM memory_uses").fetchone()[0] == 1


def test_tier_is_derived_from_ledger(db):
    proven, disputed = add_obs(db, "proven"), add_obs(db, "disputed")
    for index in range(3):
        win(db, proven, f"p-{index}")
    for index in range(2):
        win(db, disputed, f"d-{index}", status="NEGATIVE")
    stats = experience_stats(db, [proven, disputed])
    assert stats[proven]["tier"] == "proven"
    assert stats[disputed]["tier"] == "disputed"
    win(db, proven, "p-loss", status="NEGATIVE")
    assert experience_stats(db, [proven])[proven]["tier"] == "tested"


def test_mixed_and_unknown_outcomes_are_not_counted(db):
    obs = add_obs(db, "mixed")
    win(db, obs, "t-mixed", status="MIXED")
    win(db, obs, "t-unknown", status="UNKNOWN")
    stat = experience_stats(db)[obs]
    assert (stat["wins"], stat["losses"], stat["uses"], stat["pending"]) == (0, 0, 2, 0)


def test_wilson_and_tier_boundaries():
    assert wilson_lower_bound(0, 0) == 0.0
    assert wilson_lower_bound(1, 0) < wilson_lower_bound(3, 0) < wilson_lower_bound(10, 0) < 1.0
    assert wilson_lower_bound(3, 3) < wilson_lower_bound(3, 0)
    assert experience_tier(0, 0) == "untested"
    assert experience_tier(2, 0) == "tested"
    assert experience_tier(3, 0) == "proven"
    assert experience_tier(2, 2) == "tested"
    assert experience_tier(1, 2) == "disputed"


def test_boost_reorders_by_evidence_and_leaves_others_untouched():
    results = [
        {"id": 1, "score": 1.00},
        {"id": 2, "score": 0.95},
        {"id": 3, "score": 0.90},
    ]
    stats = {
        1: {"wins": 0, "losses": 4},
        2: {"wins": 5, "losses": 0},
    }
    boosted = apply_experience_boost(results, stats)
    assert [row["id"] for row in boosted] == [2, 3, 1]
    assert "experience" in boosted[0] and "experience" not in boosted[1]
    assert boosted[1] == {"id": 3, "score": 0.90}
    assert apply_experience_boost(results, {}) == results


def test_tools_round_trip_and_report(live):
    obs = add_obs(live, "tool path")
    for index in range(3):
        used = server.erinys_use([obs], f"task-{index}", "followed it")
        assert used["ok"], used
        done = server.erinys_outcome(f"task-{index}", "POSITIVE", VERIFIER, {str(obs): 0.8})
        assert done["ok"] and done["data"]["credited"] == [obs]
    report = server.erinys_experience(tier="proven")["data"]
    assert report["summary"] == {"proven": 1}
    assert [(row["id"], row["wins"]) for row in report["memories"]] == [(obs, 3)]
    assert server.erinys_experience(project="elsewhere")["data"]["memories"] == []
    ledger = server.erinys_experience(task_key="task-0")["data"]["ledger"]
    assert ledger[0]["verified_by"] == VERIFIER and ledger[0]["outcome_status"] == "POSITIVE"


def test_tools_return_error_envelopes(live):
    obs = add_obs(live, "errors")
    assert server.erinys_use([424242], "t", "used")["error"]["code"] == "NOT_FOUND"
    assert server.erinys_outcome("missing", "POSITIVE")["error"]["code"] == "NOT_FOUND"
    assert server.erinys_experience(tier="legendary")["error"]["code"] == "VALIDATION"
    server.erinys_use([obs], "t", "used")
    server.erinys_outcome("t", "POSITIVE", VERIFIER, {str(obs): 0.9})
    assert server.erinys_use([obs], "t", "again")["error"]["code"] == "VALIDATION"


def test_search_boost_is_off_by_default_and_opt_in(live, monkeypatch):
    weak, strong = add_obs(live, "weak"), add_obs(live, "strong")
    for index in range(4):
        win(live, strong, f"s-{index}")
    base = [
        {"id": weak, "title": "weak", "content": "weak", "score": 1.0, "metadata": None},
        {"id": strong, "title": "strong", "content": "strong", "score": 0.95, "metadata": None},
    ]
    monkeypatch.setattr(server, "_search_results", lambda *args: [dict(row) for row in base])
    monkeypatch.setattr(server, "_record_claim_shadow", lambda *args: None)
    off = server.erinys_search("anything")["data"]["results"]
    assert [row["id"] for row in off] == [weak, strong]
    assert all("experience" not in row for row in off)
    monkeypatch.setattr(server._CONFIG, "experience_boost_enabled", True)
    on = server.erinys_search("anything")["data"]["results"]
    assert [row["id"] for row in on] == [strong, weak]
    assert on[0]["experience"]["wins"] == 4


def test_prune_protects_memory_with_a_credited_win(live):
    old = datetime.now(timezone.utc) - timedelta(days=2000)
    earned, idle = add_obs(live, "earned", old), add_obs(live, "idle", old)
    win(live, earned, "t-earned")
    result = server.erinys_prune(threshold=0.1, dry_run=True)["data"]
    assert [row["id"] for row in result["candidates"]] == [idle]
    assert [row["id"] for row in result["protected"]] == [earned]


def test_deleting_a_memory_removes_its_ledger_rows(db):
    obs = add_obs(db, "to forget")
    win(db, obs, "t-1")
    db.execute("DELETE FROM observations WHERE id = ?", [obs])
    db.commit()
    assert db.execute("SELECT COUNT(*) FROM memory_uses").fetchone()[0] == 0


def test_uncredited_outcomes_are_counted_but_earn_nothing(db):
    """手柄なしの成果は生の件数にだけ出る。tier と score は動かない。"""
    obs_id = add_obs(db, "seen but not credited")
    for index, status in enumerate(["POSITIVE", "POSITIVE", "POSITIVE", "NEGATIVE"]):
        record_uses(db, [obs_id], f"raw-{index}", "declared")
        record_outcome(db, f"raw-{index}", status, verified_by=["next human turn"])
    stat = experience_stats(db, [obs_id])[obs_id]
    assert (stat["seen_positive"], stat["seen_negative"]) == (3, 1)
    assert (stat["wins"], stat["losses"], stat["tier"]) == (0, 0, "untested")

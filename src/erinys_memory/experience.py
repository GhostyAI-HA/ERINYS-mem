"""Experience layer: 使用と成果の台帳から、記憶の「実績」を導く。

Storage → Reflection → Experience の3段目。検索された回数ではなく、
「使うと宣言された記憶が、検証つきの成果にどう効いたか」だけを数える。

不変条件 (fail-closed):
- 使用は成果より先に宣言する。成果が付いたタスクへ後から使用を足せない。
- 成果は1タスク1回。書き換えない。
- 実績に数えるのは、帰属が明示され (ACCEPTED)、確信度が閾値以上で、
  検証者 (verified_by) が1つ以上ある行だけ。
- tier は台帳から毎回導く。保存しないので、台帳とずれない。
"""

from __future__ import annotations

import json
import math
from contextlib import contextmanager
from datetime import datetime, timezone
from typing import Any, Iterable, Iterator, Mapping

from ._sqlite import sqlite3
from .claim_contracts import MIN_ATTRIBUTION_CONFIDENCE, AttributionStatus, OutcomeStatus

PROVEN_MIN_WINS = 3
DISPUTED_MIN_LOSSES = 2
EXPERIENCE_BOOST_WEIGHT = 0.25
WILSON_Z = 1.96

MEMORY_USES_DDL = """
CREATE TABLE IF NOT EXISTS memory_uses (
  id                     INTEGER PRIMARY KEY AUTOINCREMENT,
  observation_id         INTEGER NOT NULL
                         REFERENCES observations(id) ON DELETE CASCADE,
  task_key               TEXT NOT NULL CHECK(length(task_key) > 0),
  usage                  TEXT NOT NULL CHECK(length(usage) > 0),
  session_id             TEXT,
  used_at                DATETIME NOT NULL,
  outcome_status         TEXT NOT NULL DEFAULT 'UNKNOWN' CHECK(outcome_status IN (
                           'POSITIVE','NEGATIVE','MIXED','UNKNOWN'
                         )),
  attribution_status     TEXT NOT NULL DEFAULT 'UNRESOLVED' CHECK(attribution_status IN (
                           'ACCEPTED','REJECTED','UNRESOLVED'
                         )),
  attribution_confidence REAL CHECK(
                           attribution_confidence IS NULL
                           OR (attribution_confidence >= 0.0 AND attribution_confidence <= 1.0)
                         ),
  verified_by            TEXT CHECK(verified_by IS NULL OR json_valid(verified_by)),
  outcome_at             DATETIME,
  UNIQUE(observation_id, task_key)
);
CREATE INDEX IF NOT EXISTS idx_memory_uses_task ON memory_uses(task_key);
CREATE INDEX IF NOT EXISTS idx_memory_uses_observation ON memory_uses(observation_id);
"""

# 実績に数える行の条件。OutcomeAttributionReceipt.reinforcement_eligible と同じ考え方。
_CREDITED = (
    "attribution_status = 'ACCEPTED' "
    f"AND attribution_confidence >= {MIN_ATTRIBUTION_CONFIDENCE} "
    "AND verified_by IS NOT NULL AND json_array_length(verified_by) > 0"
)

_STATS_SQL = f"""
SELECT observation_id,
       COUNT(*) AS uses,
       SUM(CASE WHEN outcome_at IS NULL THEN 1 ELSE 0 END) AS pending,
       SUM(CASE WHEN outcome_status = 'POSITIVE' AND {_CREDITED} THEN 1 ELSE 0 END) AS wins,
       SUM(CASE WHEN outcome_status = 'NEGATIVE' AND {_CREDITED} THEN 1 ELSE 0 END) AS losses,
       SUM(CASE WHEN outcome_status = 'POSITIVE' THEN 1 ELSE 0 END) AS seen_positive,
       SUM(CASE WHEN outcome_status = 'NEGATIVE' THEN 1 ELSE 0 END) AS seen_negative,
       MAX(used_at) AS last_used_at
FROM memory_uses
"""


@contextmanager
def _write_lock(db: sqlite3.Connection) -> Iterator[None]:
    """確認と書込を1つの取引にまとめる。別プロセスとの競合で不変条件を破らない。"""
    if db.in_transaction:
        db.commit()
    db.execute("BEGIN IMMEDIATE")
    try:
        yield
        db.commit()
    except Exception:
        db.rollback()
        raise


def _clean_ids(observation_ids: Iterable[int]) -> list[int]:
    ids = list(dict.fromkeys(int(value) for value in observation_ids))
    if not ids:
        raise ValueError("observation_ids must not be empty")
    return ids


def _require_text(name: str, value: str) -> str:
    text = (value or "").strip()
    if not text:
        raise ValueError(f"{name} must not be empty")
    return text


def _task_rows(db: sqlite3.Connection, task_key: str) -> list[sqlite3.Row]:
    return db.execute(
        "SELECT * FROM memory_uses WHERE task_key = ? ORDER BY id", [task_key]
    ).fetchall()


def _missing_observations(db: sqlite3.Connection, ids: list[int]) -> list[int]:
    marks = ",".join("?" * len(ids))
    found = {
        int(row[0])
        for row in db.execute(f"SELECT id FROM observations WHERE id IN ({marks})", ids)
    }
    return [obs_id for obs_id in ids if obs_id not in found]


def record_uses(
    db: sqlite3.Connection,
    observation_ids: Iterable[int],
    task_key: str,
    usage: str,
    session_id: str | None = None,
    now: datetime | None = None,
) -> dict[str, Any]:
    """このタスクの判断に使った記憶を宣言する。成果より先に呼ぶ。"""
    ids = _clean_ids(observation_ids)
    task = _require_text("task_key", task_key)
    how = _require_text("usage", usage)
    missing = _missing_observations(db, ids)
    if missing:
        raise LookupError(f"observation not found: {missing}")
    stamp = now or datetime.now(timezone.utc)
    with _write_lock(db):
        existing = _task_rows(db, task)
        if any(row["outcome_at"] is not None for row in existing):
            raise ValueError(f"task already has an outcome; uses are closed: {task}")
        already = {int(row["observation_id"]) for row in existing}
        new_ids = [obs_id for obs_id in ids if obs_id not in already]
        db.executemany(
            "INSERT INTO memory_uses(observation_id, task_key, usage, session_id, used_at) "
            "VALUES (?, ?, ?, ?, ?)",
            [(obs_id, task, how, session_id, stamp) for obs_id in new_ids],
        )
    return {
        "task_key": task,
        "recorded": new_ids,
        "already_recorded": [obs_id for obs_id in ids if obs_id in already],
    }


def _attribution_for(
    obs_id: int, attributions: Mapping[int, float] | None,
) -> tuple[str, float | None]:
    """明示された帰属だけを採る。指定が無い記憶は UNRESOLVED のまま。"""
    if attributions is None or obs_id not in attributions:
        return AttributionStatus.UNRESOLVED.value, None
    confidence = float(attributions[obs_id])
    if not 0.0 <= confidence <= 1.0:
        raise ValueError("attribution confidence must be between 0.0 and 1.0")
    accepted = confidence >= MIN_ATTRIBUTION_CONFIDENCE
    status = AttributionStatus.ACCEPTED if accepted else AttributionStatus.REJECTED
    return status.value, confidence


def _normalize_attributions(
    attributions: Mapping[Any, float] | None,
) -> dict[int, float] | None:
    if attributions is None:
        return None
    return {int(key): float(value) for key, value in attributions.items()}


def record_outcome(
    db: sqlite3.Connection,
    task_key: str,
    status: str,
    verified_by: Iterable[str] | None = None,
    attributions: Mapping[Any, float] | None = None,
    now: datetime | None = None,
) -> dict[str, Any]:
    """タスクの成果を、先に宣言された使用へ結びつける。1タスク1回。"""
    task = _require_text("task_key", task_key)
    outcome = OutcomeStatus(str(status).upper())
    credits = _normalize_attributions(attributions)
    verifiers = [text for item in (verified_by or []) if (text := str(item).strip())]
    stamp = now or datetime.now(timezone.utc)
    credited: list[int] = []
    with _write_lock(db):
        rows = _task_rows(db, task)
        if not rows:
            raise LookupError(f"no uses recorded for task: {task}")
        if any(row["outcome_at"] is not None for row in rows):
            raise ValueError(f"outcome already recorded for task: {task}")
        used = {int(row["observation_id"]) for row in rows}
        unknown = sorted(set(credits or {}) - used)
        if unknown:
            raise ValueError(f"attribution for memories not used in this task: {unknown}")
        for row in rows:
            obs_id = int(row["observation_id"])
            attribution, confidence = _attribution_for(obs_id, credits)
            db.execute(
                "UPDATE memory_uses SET outcome_status = ?, attribution_status = ?, "
                "attribution_confidence = ?, verified_by = ?, outcome_at = ? WHERE id = ?",
                [outcome.value, attribution, confidence, json.dumps(verifiers), stamp, row["id"]],
            )
            if attribution == AttributionStatus.ACCEPTED.value and verifiers:
                credited.append(obs_id)
    counts = outcome in (OutcomeStatus.POSITIVE, OutcomeStatus.NEGATIVE)
    return {
        "task_key": task,
        "outcome_status": outcome.value,
        "uses": sorted(used),
        "credited": credited if counts else [],
        "verified": bool(verifiers),
    }


def wilson_lower_bound(wins: int, losses: int, z: float = WILSON_Z) -> float:
    """勝率の下限。少ない試行で高く出ないようにする。"""
    total = wins + losses
    if total <= 0:
        return 0.0
    rate = wins / total
    denominator = 1 + z * z / total
    centre = rate + z * z / (2 * total)
    margin = z * math.sqrt((rate * (1 - rate) + z * z / (4 * total)) / total)
    return max(0.0, (centre - margin) / denominator)


def experience_tier(wins: int, losses: int) -> str:
    if losses >= DISPUTED_MIN_LOSSES and losses > wins:
        return "disputed"
    if wins >= PROVEN_MIN_WINS and losses == 0:
        return "proven"
    if wins > 0 or losses > 0:
        return "tested"
    return "untested"


def _stat_record(row: sqlite3.Row) -> dict[str, Any]:
    wins, losses = int(row["wins"] or 0), int(row["losses"] or 0)
    return {
        "uses": int(row["uses"]),
        "pending": int(row["pending"] or 0),
        "wins": wins,
        "losses": losses,
        # 手柄の有無を問わない生の件数。tier と score には入れない
        "seen_positive": int(row["seen_positive"] or 0),
        "seen_negative": int(row["seen_negative"] or 0),
        "score": round(wilson_lower_bound(wins, losses), 4),
        "tier": experience_tier(wins, losses),
        "last_used_at": row["last_used_at"],
    }


def experience_stats(
    db: sqlite3.Connection, observation_ids: Iterable[int] | None = None,
) -> dict[int, dict[str, Any]]:
    """記憶ごとの実績。台帳に1行も無い記憶は返さない。"""
    if observation_ids is None:
        rows = db.execute(_STATS_SQL + "GROUP BY observation_id").fetchall()
    else:
        ids = list(dict.fromkeys(int(value) for value in observation_ids))
        if not ids:
            return {}
        marks = ",".join("?" * len(ids))
        rows = db.execute(
            _STATS_SQL + f"WHERE observation_id IN ({marks}) GROUP BY observation_id", ids,
        ).fetchall()
    return {int(row["observation_id"]): _stat_record(row) for row in rows}


def has_credited_win(db: sqlite3.Connection, observation_id: int) -> bool:
    row = db.execute(
        "SELECT 1 FROM memory_uses WHERE observation_id = ? "
        f"AND outcome_status = 'POSITIVE' AND {_CREDITED} LIMIT 1",
        [observation_id],
    ).fetchone()
    return row is not None


def apply_experience_boost(
    results: list[dict[str, Any]],
    stats: Mapping[int, Mapping[str, Any]],
    weight: float = EXPERIENCE_BOOST_WEIGHT,
) -> list[dict[str, Any]]:
    """実績のある記憶の順位を上げ、負けが込んだ記憶を下げる。安定ソート。"""
    boosted: list[dict[str, Any]] = []
    for result in results:
        stat = stats.get(int(result["id"]))
        if stat is None:
            boosted.append(result)
            continue
        wins, losses = int(stat["wins"]), int(stat["losses"])
        factor = 1.0 + weight * (wilson_lower_bound(wins, losses) - wilson_lower_bound(losses, wins))
        score = float(result.get("score") or 0.0) * factor
        boosted.append({**result, "score": score, "experience": dict(stat)})
    return sorted(boosted, key=lambda item: float(item.get("score") or 0.0), reverse=True)


def task_ledger(db: sqlite3.Connection, task_key: str) -> list[dict[str, Any]]:
    records = []
    for row in _task_rows(db, _require_text("task_key", task_key)):
        record = dict(row)
        record["verified_by"] = json.loads(record["verified_by"]) if record["verified_by"] else []
        records.append(record)
    return records

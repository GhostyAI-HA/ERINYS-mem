"""ERINYS FastMCP server と全 tool 実装。"""

from __future__ import annotations

import json
import logging
import math
import os
import re
import shutil
from ._sqlite import sqlite3
import struct
import tempfile
from datetime import datetime, timezone
from pathlib import Path
from threading import Lock
from typing import Any, Callable, Mapping

from fastmcp import FastMCP
from pydantic import ValidationError

from .access import (
    AccessDeniedError, Capability, RequestContext, authorize_project, authorize_record,
)
from .backfill import BackfillError, BackfillService
from .backfill_contracts import (
    BackfillMode,
    BackfillRequest,
    backfill_validation_code,
    backfill_validation_message,
)
from .collider import MemoryCollider, get_collision, pair_similarity, save_collision
from .claim_shadow_runtime import claim_shadow_enabled, observe_shadow_search
from .config import ErinysConfig
from .receipt_resolution import resolve_receipts, separate_sources
from .temporal import current_filter
from .provenance import build_provenance
from .sentry import (
    blocked_count,
    build_memory_safety,
    excluded_for_use,
    filter_for_use,
    screen_observation,
    screen_observations,
)
from .db import (
    delete_observation_with_embedding,
    embedding_engine,
    get_db,
    init_db,
    insert_observation_with_embedding,
    update_observation,
)
from .decay import current_strength
from .distill import distill_observation
from .embedding import EmbeddingEngine, serialize_f32
from .experience import (
    apply_experience_boost,
    experience_stats,
    has_credited_win,
    record_outcome,
    record_uses,
    task_ledger,
)
from .graph import GraphEngine, VALID_RELATIONS, create_edge, traverse
from .policy import admit_memory, policy_is_active, retrieve_policy
from .search import rrf_hybrid_search, focus_query_for_embedding, assess_answerability
from .session import SessionManager, end_session, get_recent_sessions, save_session_summary, start_session
from .temporal import conflict_check, query_as_of, supersede_observation

logger = logging.getLogger(__name__)
logging.basicConfig(level=logging.INFO)

VALID_TYPES = {
    "manual",
    "decision",
    "architecture",
    "bugfix",
    "pattern",
    "config",
    "discovery",
    "learning",
    "anti_pattern",
    "meta_knowledge",
}
VALID_SCOPES = {"project", "personal", "global"}
VALID_DISTILLATION_LEVELS = {"concrete", "abstract", "meta"}
SECRET_PATTERNS = [
    re.compile(r"(?i)(api[_-]?key|token|secret)\s*[:=]\s*([^\s,;]+)"),
    re.compile(r"\bsk-[A-Za-z0-9]{20,}\b"),
]
SERVER_CONTROLLED_METADATA = frozenset({
    "action_authority",
    "historical_value",
    "imported_at",
    "legal_retention",
    "memory_safety",
    "policy_authority",
    "provenance",
    "risk_class",
    "source_class",
    "verification_state",
})
MCP_BACKFILL_MAX_ITEMS = 100

mcp = FastMCP("ERINYS")
_CONFIG = ErinysConfig()
_DB: sqlite3.Connection | None = None
_DB_LOCK = Lock()
_COLLIDER = MemoryCollider(_CONFIG)


class ContentTooLongError(ValueError):
    """max_content_length / max_title_length 違反。"""


def _ok(data: Any) -> dict[str, Any]:
    return {"ok": True, "data": data, "error": None}


def _error(code: str, message: str) -> dict[str, Any]:
    return {"ok": False, "data": None, "error": {"message": message, "code": code}}


def _map_integrity_error(exc: sqlite3.IntegrityError) -> dict[str, Any]:
    message = str(exc)
    if "UNIQUE constraint failed" in message:
        return _error("DUPLICATE", message)
    if "CHECK constraint failed" in message or "FOREIGN KEY constraint failed" in message:
        return _error("VALIDATION", message)
    return _error("DB_ERROR", message)


def _envelope(
    capability: Capability, action: Callable[[], Any], *, whole_db: bool = False,
) -> dict[str, Any]:
    try:
        context = _request_context()
        if capability not in context.capabilities:
            raise AccessDeniedError(f"capability denied: {capability.value}")
        if whole_db:
            _authorize_database(context, capability)
        return _ok(action())
    except BackfillError as exc:
        return _error(exc.code, str(exc))
    except (PolicyDeniedError, AccessDeniedError) as exc:
        return _error("POLICY_DENIED", str(exc))
    except LookupError as exc:
        return _error("NOT_FOUND", str(exc))
    except ContentTooLongError as exc:
        return _error("CONTENT_TOO_LONG", str(exc))
    except sqlite3.IntegrityError as exc:
        return _map_integrity_error(exc)
    except ValueError as exc:
        return _error("VALIDATION", str(exc))
    except RuntimeError as exc:
        code = "EMBEDDING_ERROR" if "embed" in str(exc).lower() else "DB_ERROR"
        return _error(code, str(exc))
    except sqlite3.DatabaseError as exc:
        return _error("DB_ERROR", str(exc))
    except Exception as exc:
        logger.exception("Unhandled ERINYS error")
        return _error("DB_ERROR", str(exc))


def _db_path() -> str:
    return _CONFIG.db_path


def _maybe_backup_on_init() -> None:
    if not _CONFIG.db_backup_on_init or _db_path() == ":memory:":
        return
    source = Path(_db_path()).expanduser()
    if not source.exists():
        return
    backup = source.with_suffix(f"{source.suffix}.bak")
    shutil.copy2(source, backup)


def _db() -> sqlite3.Connection:
    global _DB
    with _DB_LOCK:
        if _DB is None:
            _maybe_backup_on_init()
            _DB = init_db(_CONFIG)
        return _DB


def _embedding() -> EmbeddingEngine:
    return embedding_engine


def _graph() -> GraphEngine:
    return GraphEngine(_db())


def _sessions() -> SessionManager:
    return SessionManager(_db())


def _decode_json(value: object) -> object:
    if isinstance(value, str) and value:
        return json.loads(value)
    return value


def _normalize_observation(row: sqlite3.Row | Mapping[str, object]) -> dict[str, Any]:
    record = dict(row)
    record["metadata"] = _decode_json(record.get("metadata"))
    return record


def _normalize_prompt(row: sqlite3.Row) -> dict[str, Any]:
    return dict(row)


def _now() -> datetime:
    return datetime.now(timezone.utc)


class PolicyDeniedError(PermissionError):
    """P0-7: a write violated the configured memory access policy."""


def _parse_env_list(name: str) -> list[str] | None:
    """Read a comma-separated env var into a list, or ``None`` if unset.

    Unset (no key) → ``None`` (no constraint). Set-but-empty (``""``) →
    ``[]`` (a real deny-everything constraint), so an operator can lock a
    surface down explicitly rather than accidentally disabling the gate.
    """
    if name not in os.environ:
        return None
    raw = os.environ[name]
    return [item.strip() for item in raw.split(",") if item.strip()]


def _intersect(server: list[str] | None, requested: list[str] | None) -> list[str] | None:
    if server is None:
        return requested
    if requested is None:
        return server
    return [item for item in requested if item in server]


def _resolve_allowed_projects(explicit: list[str] | None) -> list[str] | None:
    fixed = None if "*" in _CONFIG.allowed_projects else list(_CONFIG.allowed_projects)
    current = _parse_env_list("ERINYS_ALLOWED_PROJECTS")
    if current and "*" in current:
        current = None
    return _intersect(_intersect(fixed, current), explicit)


def _resolve_allowed_scopes(explicit: list[str] | None) -> list[str] | None:
    fixed = None if set(_CONFIG.allowed_scopes) == VALID_SCOPES else list(_CONFIG.allowed_scopes)
    return _intersect(_intersect(fixed, _parse_env_list("ERINYS_ALLOWED_SCOPES")), explicit)


def _write_view(record: dict[str, Any]) -> dict[str, Any]:
    # 書き込み権限だけでは既存の本文やメタデータを返さない。
    if _visible(record):
        return record
    return {"id": record["id"]}


def _request_context() -> RequestContext:
    context = RequestContext.from_config(_CONFIG)
    projects = _resolve_allowed_projects(None)
    scopes = _resolve_allowed_scopes(None)
    return context.model_copy(update={
        "allowed_projects": frozenset(["*"] if projects is None else projects),
        "allowed_scopes": frozenset(VALID_SCOPES if scopes is None else scopes),
    })


def _authorize_database(context: RequestContext, capability: Capability) -> None:
    # 全件を扱う処理は一部の案件やスコープに制限された状態では実行しない。
    if "*" not in context.allowed_projects or context.allowed_scopes != VALID_SCOPES:
        raise AccessDeniedError("operation requires unrestricted projects and scopes")
    authorize_project(context, None, "global", capability)


def _authorize_row(record: Mapping[str, object], capability: Capability) -> None:
    context = _request_context()
    if record.get("scope") == "project" and record.get("project") is None:
        # 従来の案件未指定レコードには全案件とグローバル権限が必要。
        if "*" not in context.allowed_projects or "project" not in context.allowed_scopes:
            raise AccessDeniedError("project required by server policy")
        authorize_project(context, None, "global", capability)
        return
    authorize_record(context, record, capability)


def _visible(record: Mapping[str, object], capability: Capability = Capability.READ) -> bool:
    try:
        _authorize_row(record, capability)
    except AccessDeniedError:
        return False
    return True


def _checked_record(obs_id: int, capability: Capability) -> dict[str, Any]:
    record = _fetch_observation(obs_id)
    _authorize_row(record, capability)
    return record


def _authorize_session(session_id: str | None) -> None:
    if session_id is None:
        return
    row = _db().execute("SELECT project FROM sessions WHERE id = ?", [session_id]).fetchone()
    if row is not None:
        _authorize_row({"project": row["project"], "scope": "project"}, Capability.WRITE)


def _redact_text(text: str) -> str:
    if not _CONFIG.redact_secret_patterns:
        return text
    masked = text
    for pattern in SECRET_PATTERNS:
        masked = pattern.sub(lambda match: f"{match.group(1)}=[REDACTED]" if match.groups() else "[REDACTED]", masked)
    return masked


def _validate_title(title: str) -> None:
    if not title.strip():
        raise ValueError("title must not be empty")
    if len(title) > _CONFIG.max_title_length:
        raise ContentTooLongError("title exceeds max_title_length")


def _validate_content(content: str) -> None:
    if not content.strip():
        raise ValueError("content must not be empty")
    if len(content) > _CONFIG.max_content_length:
        raise ContentTooLongError("content exceeds max_content_length")


def _validate_type(obs_type: str) -> None:
    if obs_type not in VALID_TYPES:
        raise ValueError(f"invalid type: {obs_type}")


def _validate_scope(scope: str) -> None:
    if scope not in VALID_SCOPES:
        raise ValueError(f"invalid scope: {scope}")


def _validate_relation(relation: str) -> None:
    if relation not in VALID_RELATIONS:
        raise ValueError(f"invalid relation: {relation}")


def _validate_limit(limit: int) -> int:
    if limit <= 0:
        raise ValueError("limit must be positive")
    return min(limit, _CONFIG.max_search_limit)


def _validate_metadata_filter(metadata_filter: dict[str, object] | None) -> None:
    if metadata_filter is not None and not isinstance(metadata_filter, dict):
        raise ValueError("metadata_filter must be a dict")


def _backfill_validation_error(exc: ValidationError) -> BackfillError:
    code = backfill_validation_code(exc)
    return BackfillError(code, backfill_validation_message(code))


def _backfill_request(
    run_key: str, items: list[dict[str, object]], mode: str,
    expected_plan_digest: str | None, repair_temporal_projection: bool,
) -> BackfillRequest:
    payload = {
        "run_key": run_key, "items": items, "mode": mode,
        "expected_plan_digest": expected_plan_digest,
        "repair_temporal_projection": repair_temporal_projection,
    }
    try:
        return BackfillRequest.model_validate(payload)
    except ValidationError as exc:
        raise _backfill_validation_error(exc) from exc


def _backfill_service() -> BackfillService:
    return BackfillService(
        _db(), _CONFIG, _embedding().embed_batch, _redact_text,
        max_items=min(_CONFIG.backfill_max_items, MCP_BACKFILL_MAX_ITEMS),
    )


def _local_backfill_service() -> BackfillService:
    return BackfillService(
        _db(), _CONFIG, _embedding().embed_batch, _redact_text,
    )


def run_backfill_local(
    request: BackfillRequest,
    *,
    allow_historical: bool = False,
    allow_global: bool = False,
) -> dict[str, object]:
    service = _local_backfill_service()
    if request.mode is BackfillMode.APPLY:
        return service.apply(
            request, allow_historical=allow_historical, allow_global=allow_global,
        )
    return service.plan(
        request, allow_historical=allow_historical, allow_global=allow_global,
    )


def rollback_backfill_local(
    run_id: str,
    dry_run: bool = True,
) -> dict[str, object]:
    return _local_backfill_service().rollback(run_id, dry_run)


def _session_exists(session_id: str) -> bool:
    row = _db().execute("SELECT 1 FROM sessions WHERE id = ?", [session_id]).fetchone()
    return row is not None


def _fetch_observation(obs_id: int) -> dict[str, Any]:
    row = _db().execute("SELECT * FROM observations WHERE id = ?", [obs_id]).fetchone()
    if row is None:
        raise LookupError(f"observation not found: {obs_id}")
    return _normalize_observation(row)


def _fetch_prompt(prompt_id: int) -> dict[str, Any]:
    row = _db().execute("SELECT * FROM prompts WHERE id = ?", [prompt_id]).fetchone()
    if row is None:
        raise LookupError(f"prompt not found: {prompt_id}")
    return _normalize_prompt(row)


def _fetch_embedding_blob(obs_id: int) -> bytes:
    row = _db().execute(
        "SELECT embedding FROM vec_observations WHERE rowid = ?",
        [obs_id],
    ).fetchone()
    if row is None:
        raise LookupError(f"embedding not found: {obs_id}")
    return bytes(row[0])


def _vector_from_blob(blob: bytes) -> list[float]:
    count = len(blob) // 4
    return list(struct.unpack(f"<{count}f", blob))


def _cosine_similarity(left: list[float], right: list[float]) -> float:
    dot = sum(a * b for a, b in zip(left, right))
    left_norm = math.sqrt(sum(value * value for value in left))
    right_norm = math.sqrt(sum(value * value for value in right))
    if left_norm == 0.0 or right_norm == 0.0:
        return 0.0
    return dot / (left_norm * right_norm)


def _infer_flags(obs_type: str) -> tuple[int, int]:
    return int(obs_type == "anti_pattern"), int(obs_type == "pattern")


def _find_topic_key_owner(project: str | None, scope: str, topic_key: str) -> int | None:
    row = _db().execute(
        """
        SELECT id
        FROM observations
        WHERE ((project = ?) OR (project IS NULL AND ? IS NULL))
          AND scope = ?
          AND topic_key = ?
        """,
        [project, project, scope, topic_key],
    ).fetchone()
    return None if row is None else int(row["id"])


def _upsert_fields(payload: Mapping[str, object]) -> dict[str, object]:
    return {
        "title": payload["title"],
        "content": payload["content"],
        "type": payload["type"],
        "project": payload["project"],
        "scope": payload["scope"],
        "is_anti_pattern": payload["is_anti_pattern"],
        "is_pattern": payload["is_pattern"],
        "source": payload["source"],
        "embedding_model": payload["embedding_model"],
        "topic_key": payload["topic_key"],
        "metadata": payload["metadata"],
        "session_id": payload["session_id"],
    }


def _audit(
    operation: str,
    target_type: str | None = None,
    target_id: int | None = None,
    detail: dict[str, object] | None = None,
) -> None:
    if not _CONFIG.enable_audit_log:
        return
    try:
        _db().execute(
            """
            INSERT INTO audit_log(operation, target_type, target_id, detail)
            VALUES (?, ?, ?, ?)
            """,
            [
                operation,
                target_type,
                target_id,
                json.dumps(detail, ensure_ascii=False) if detail is not None else None,
            ],
        )
        _db().commit()
    except sqlite3.DatabaseError:
        logger.warning("Failed to write audit_log for %s", operation)


def _record_claim_shadow(
    query: str,
    project: str | None,
    results: list[dict[str, Any]],
    intended_use: str,
) -> None:
    if not claim_shadow_enabled():
        return
    receipt = observe_shadow_search(_db(), query, project, results, intended_use)
    if receipt is None:
        return
    _audit("claim_shadow", "retrieval", None, receipt.model_dump(mode="json"))


def _observation_payload(
    title: str, content: str, obs_type: str, project: str | None, scope: str,
    topic_key: str | None, session_id: str | None,
    metadata: dict[str, object] | None, source: str = "user",
    principal: str | None = None, derived_via: str = "save",
    parents: list[int] | None = None, source_class: str | None = None,
) -> dict[str, object]:
    _validate_observation_input(title, content, obs_type, scope, session_id)
    is_anti_pattern, is_pattern = _infer_flags(obs_type)
    enriched = _enriched_metadata(
        metadata, source, principal, derived_via, parents, source_class,
    )
    return _observation_payload_fields(
        title, content, obs_type, project, scope, topic_key, session_id,
        source, is_anti_pattern, is_pattern, enriched,
    )


def _observation_payload_fields(
    title: str, content: str, obs_type: str, project: str | None, scope: str,
    topic_key: str | None, session_id: str | None, source: str,
    is_anti_pattern: int, is_pattern: int, metadata: dict[str, object],
) -> dict[str, object]:
    return {
        "title": _redact_text(title), "content": _redact_text(content),
        "type": obs_type, "project": project, "scope": scope,
        "is_anti_pattern": is_anti_pattern, "is_pattern": is_pattern,
        "source": source, "embedding_model": _embedding().model_name,
        "topic_key": topic_key, "metadata": metadata, "session_id": session_id,
    }


def _validate_observation_input(
    title: str, content: str, obs_type: str, scope: str, session_id: str | None,
) -> None:
    _validate_title(title)
    _validate_content(content)
    _validate_type(obs_type)
    _validate_scope(scope)
    if session_id is not None and not _session_exists(session_id):
        raise LookupError(f"session not found: {session_id}")


def _enriched_metadata(
    metadata: dict[str, object] | None, source: str, principal: str | None,
    derived_via: str, parents: list[int] | None, source_class: str | None,
) -> dict[str, object]:
    enriched = _caller_metadata(metadata)
    enriched["provenance"] = build_provenance(source, principal, derived_via, parents)
    enriched["memory_safety"] = build_memory_safety(source, derived_via, source_class)
    return enriched


def _caller_metadata(metadata: dict[str, object] | None) -> dict[str, object]:
    supplied = dict(metadata) if isinstance(metadata, dict) else {}
    return {
        key: value for key, value in supplied.items()
        if key not in SERVER_CONTROLLED_METADATA
    }


def _persist_observation(
    payload: dict[str, object],
    *,
    embedding: list[float] | None = None,
) -> tuple[dict[str, Any], str]:
    existing_id = None
    topic_key = payload.get("topic_key")
    if isinstance(topic_key, str):
        existing_id = _find_topic_key_owner(
            payload.get("project"),
            str(payload["scope"]),
            topic_key,
        )
    if existing_id is not None:
        update_observation(_db(), existing_id, _upsert_fields(payload))
        return _fetch_observation(existing_id), "updated"
    vector = embedding or _embedding().embed(str(payload["content"]))
    obs_id = insert_observation_with_embedding(_db(), payload, serialize_f32(vector))
    return _fetch_observation(obs_id), "created"


def _search_results(
    query: str,
    project: str | None,
    limit: int,
    include_anti_patterns: bool,
    include_distilled: bool,
    metadata_filter: dict[str, object] | None,
    intended_use: str = "context",
) -> list[dict[str, Any]]:
    _validate_metadata_filter(metadata_filter)
    normalized_limit = _validate_limit(limit)
    focused_text = focus_query_for_embedding(query)
    search_embedding = _embedding().embed(query)
    focused_emb = None
    if focused_text != query:
        focused_emb = _embedding().embed(focused_text)
    results = rrf_hybrid_search(
        _db(),
        query,
        search_embedding,
        project=project,
        metadata_filter=metadata_filter,
        limit=min(normalized_limit * 5, _CONFIG.max_search_limit),
        k=_CONFIG.rrf_k,
        fts_weight=_CONFIG.fts_weight,
        vec_weight=_CONFIG.vec_weight,
        focused_embedding=focused_emb,
        as_of=_now(),  # anchor relative-date queries ("last Tuesday") to now
    )
    filtered: list[dict[str, Any]] = []
    for row in results:
        record = _normalize_observation(row)
        if not include_anti_patterns and bool(record.get("is_anti_pattern")):
            continue
        if not include_distilled and record.get("distillation_level") is not None:
            continue
        if excluded_for_use(record, intended_use):
            continue
        filtered.append(record)
    if intended_use == "evidence" and filtered:
        clause, values = current_filter(_now().isoformat())
        clauses = [clause]
        params: list[object] = list(values)
        if not include_anti_patterns:
            clauses.append("COALESCE(o.is_anti_pattern, 0) = 0")
        if not include_distilled:
            clauses.append("o.distillation_level IS NULL")
        for key, value in (metadata_filter or {}).items():
            clauses.append("json_extract(o.metadata, ?) = ?")
            params.extend([f"$.{key}", value])
        # 訂正先も同じプロジェクト、スコープ、セッションに限定する。
        changes = resolve_receipts(_db(), filtered, query, clauses, params)
        ordered = {}
        for item in filtered:
            replacement = changes.get(item["id"])
            if replacement:
                item = _normalize_observation(replacement)
                item["why_included"] = {"summary": "Later correction in the same session"}
            ordered.setdefault(item["id"], separate_sources(item))
        filtered = list(ordered.values())
    return filtered[:normalized_limit]


def _recent_observations(
    project: str | None = None,
    limit: int = 10,
    intended_use: str = "context",
) -> list[dict[str, Any]]:
    normalized_limit = _validate_limit(limit)
    # receipts are dropped for non-evidence uses, so fetch extra to still fill the limit
    fetch_limit = normalized_limit if intended_use == "evidence" else normalized_limit * 3
    if project is None:
        rows = _db().execute(
            """
            SELECT *
            FROM observations
            WHERE valid_until IS NULL
            ORDER BY created_at DESC, id DESC
            LIMIT ?
            """,
            [fetch_limit],
        ).fetchall()
    else:
        rows = _db().execute(
            """
            SELECT *
            FROM observations
            WHERE project = ? AND valid_until IS NULL
            ORDER BY created_at DESC, id DESC
            LIMIT ?
            """,
            [project, fetch_limit],
        ).fetchall()
    eligible = [record for row in rows if _visible(record := _normalize_observation(row))]
    records = filter_for_use(eligible, intended_use)[:normalized_limit]
    for record in records:
        record["effective_strength"] = current_strength(
            float(record["base_strength"]),
            record["created_at"],
            record.get("last_accessed"),
            int(record["access_count"]),
        )
    return screen_observations(records, intended_use)


def _screen_session(session: dict[str, Any], intended_use: str) -> dict[str, Any]:
    summary = session.get("summary")
    if isinstance(summary, str):
        screened = screen_observation(
            {"content": summary, "source": "agent"}, intended_use,
        )
        session["summary"] = screened["content"]
        session["summary_activation"] = screened["activation"]
    observations = session.get("observations")
    if isinstance(observations, list):
        session["observations"] = screen_observations([row for row in observations if _visible(row)], intended_use)
    return session


def _screen_session_observations(
    sessions: list[dict[str, Any]], intended_use: str,
) -> list[dict[str, Any]]:
    return [_screen_session(session, intended_use) for session in sessions]


def _count_cascade_targets(obs_id: int) -> dict[str, int]:
    edges = _db().execute(
        "SELECT COUNT(*) AS count FROM edges WHERE source_id = ? OR target_id = ?",
        [obs_id, obs_id],
    ).fetchone()
    collisions = _db().execute(
        "SELECT COUNT(*) AS count FROM collisions WHERE source_a = ? OR source_b = ?",
        [obs_id, obs_id],
    ).fetchone()
    return {
        "edges": int(edges["count"]) if edges is not None else 0,
        "collisions": int(collisions["count"]) if collisions is not None else 0,
    }


def _save_prompt_record(content: str, project: str | None, session_id: str | None) -> dict[str, Any]:
    _validate_content(content)
    if session_id is not None and not _session_exists(session_id):
        raise LookupError(f"session not found: {session_id}")
    cursor = _db().execute(
        """
        INSERT INTO prompts(content, project, session_id)
        VALUES (?, ?, ?)
        """,
        [_redact_text(content), project, session_id],
    )
    _db().commit()
    return _fetch_prompt(int(cursor.lastrowid))


def _related_wikilinks(obs_id: int) -> str:
    rows = _db().execute(
        """
        SELECT o.title, o.project, o.scope
        FROM edges e
        JOIN observations o ON o.id = e.target_id
        WHERE e.source_id = ?
        ORDER BY e.created_at ASC, e.id ASC
        """,
        [obs_id],
    ).fetchall()
    return " ".join(f"[[{row['title']}]]" for row in rows if _visible(dict(row), Capability.EXPORT))


def _render_markdown_export(project: str | None = None) -> str:
    if project is None:
        rows = _db().execute("SELECT * FROM observations ORDER BY created_at ASC, id ASC").fetchall()
    else:
        rows = _db().execute(
            "SELECT * FROM observations WHERE project = ? ORDER BY created_at ASC, id ASC",
            [project],
        ).fetchall()
    sections: list[str] = []
    for row in rows:
        record = _normalize_observation(row)
        if not _visible(record, Capability.EXPORT):
            continue
        lines = [
            f"## {record['title']}",
            f"- ID: {record['id']}",
            f"- Type: {record['type']}",
            f"- Project: {record['project'] or 'global'}",
            f"- Scope: {record['scope']}",
            f"- Valid: {record['valid_from']} -> {record['valid_until'] or 'current'}",
            "",
            str(record["content"]),
        ]
        wikilinks = _related_wikilinks(int(record["id"]))
        if wikilinks:
            lines.extend(["", f"Related: {wikilinks}"])
        sections.append("\n".join(lines))
    return "\n\n".join(sections)


def _default_backup_path() -> Path:
    timestamp = _now().strftime("%Y%m%d%H%M%S")
    if _db_path() == ":memory:":
        return Path(tempfile.gettempdir()) / f"erinys-memory-{timestamp}.db"
    source = Path(_db_path()).expanduser()
    source.parent.mkdir(parents=True, exist_ok=True)
    return source.with_name(f"{source.stem}-{timestamp}{source.suffix or '.db'}")


def _backup_database(path: str | None = None) -> dict[str, Any]:
    if path is not None:
        resolved = Path(path).expanduser().resolve()
        if _db_path() != ":memory:":
            allowed_parent = Path(_db_path()).expanduser().resolve().parent
            if not resolved.is_relative_to(allowed_parent):
                raise ValueError(f"backup path must be under {allowed_parent}")
        if resolved.suffix not in (".db", ".sqlite", ".sqlite3"):
            raise ValueError("backup path must have .db/.sqlite/.sqlite3 extension")
        backup_path = resolved
    else:
        backup_path = _default_backup_path()
    backup_path.parent.mkdir(parents=True, exist_ok=True)
    _db().execute("PRAGMA wal_checkpoint(PASSIVE)")
    target = get_db(ErinysConfig(db_path=str(backup_path)))
    try:
        _db().backup(target)
    finally:
        target.close()
    return {
        "path": str(backup_path),
        "size_bytes": backup_path.stat().st_size,
        "created_at": _now().isoformat(),
    }


def _vector_health() -> dict[str, int]:
    orphan = _db().execute(
        "SELECT COUNT(*) AS count FROM vec_observations WHERE rowid NOT IN (SELECT id FROM observations)"
    ).fetchone()
    missing = _db().execute(
        "SELECT COUNT(*) AS count FROM observations WHERE id NOT IN (SELECT rowid FROM vec_observations)"
    ).fetchone()
    return {
        "orphan_vectors": int(orphan["count"]) if orphan is not None else 0,
        "missing_vectors": int(missing["count"]) if missing is not None else 0,
    }


def _auto_link(created: list[dict[str, Any]], embeddings: list[list[float]]) -> list[dict[str, Any]]:
    edges: list[dict[str, Any]] = []
    for index, left in enumerate(created):
        for right_index in range(index + 1, len(created)):
            similarity = _cosine_similarity(embeddings[index], embeddings[right_index])
            if 0.80 <= similarity < 0.99:
                edges.append(
                    create_edge(
                        _db(),
                        int(left["id"]),
                        int(created[right_index]["id"]),
                        "similar_to",
                        weight=round(similarity, 4),
                        metadata={"auto_link": True},
                    )
                )
    return edges


def _evaluation_metrics(project: str | None = None) -> dict[str, Any]:
    if project is None:
        rows = _db().execute("SELECT * FROM observations").fetchall()
    else:
        rows = _db().execute("SELECT * FROM observations WHERE project = ?", [project]).fetchall()
    observations = [_normalize_observation(row) for row in rows]
    total = len(observations)
    active = sum(1 for record in observations if record.get("valid_until") is None)
    distilled = sum(1 for record in observations if record.get("distillation_level") is not None)
    linked = _db().execute("SELECT COUNT(*) AS count FROM edges").fetchone()
    session_bound = sum(1 for record in observations if record.get("session_id"))
    avg_strength = (
        sum(
            current_strength(
                float(record["base_strength"]),
                record["created_at"],
                record.get("last_accessed"),
                int(record["access_count"]),
            )
            for record in observations
        )
        / total
        if total
        else 0.0
    )
    metrics = {
        "total_observations": total,
        "active_ratio": active / total if total else 0.0,
        "distillation_ratio": distilled / total if total else 0.0,
        "session_coverage": session_bound / total if total else 0.0,
        "avg_effective_strength": avg_strength,
        "edge_density": (int(linked["count"]) / total) if total and linked is not None else 0.0,
        "vector_health": _vector_health(),
    }
    metrics["score"] = round(
        (
            metrics["active_ratio"]
            + metrics["distillation_ratio"]
            + metrics["session_coverage"]
            + min(metrics["avg_effective_strength"] / 2.0, 1.0)
            + min(metrics["edge_density"], 1.0)
        )
        / 5.0,
        4,
    )
    return metrics


_PROTECTED_TYPES = frozenset({"decision", "anti_pattern"})


def _flag_consolidation_conflicts(record: dict[str, Any], status: str, obs_type: str) -> list[int]:
    """保護corefact新規保存時のみ矛盾検出しmetadata['conflicts_with']に可逆フラグ(SSGM #147/A1)。
    フラグ処理は best-effort: 失敗してもsaveを壊さない(全副作用をtry内に置く)。"""
    if status != "created" or obs_type not in _PROTECTED_TYPES:
        return []
    try:
        hits = conflict_check(_db(), int(record["id"]), limit=3)
        ids = [int(hit["observation"]["id"]) for hit in hits if _visible(hit["observation"])]
        if ids:
            metadata = record.get("metadata") or {}
            safety = metadata.get("memory_safety")
            receipt = (metadata.get("finish_receipt_id") or metadata.get("schema") == "ha-memory-receipt-v1"
                       or isinstance(safety, dict) and safety.get("source_class") == "receipt")
            if not receipt:
                updated = {**metadata, "conflicts_with": ids}
                update_observation(_db(), int(record["id"]), {"metadata": updated})
                record["metadata"] = updated
            _audit("consolidation_conflict", "observation", int(record["id"]), {"conflicts": ids})
        return ids
    except Exception as exc:
        logger.warning("conflict flagging failed for %s: %s", record.get("id"), exc)
        return []


@mcp.tool
def erinys_save(
    title: str,
    content: str,
    type: str = "manual",
    project: str | None = None,
    scope: str = "project",
    topic_key: str | None = None,
    session_id: str | None = None,
    metadata: dict | None = None,
    principal: str | None = None,
    allowed_projects: list[str] | None = None,
    allowed_scopes: list[str] | None = None,
    source_class: str | None = None,
) -> dict:
    """Save a structured observation to ERINYS memory.

    principal: この記憶を書いた主体(例 claude-opus-4-8 / codex)。省略時は
    env ERINYS_PRINCIPAL → "unknown"。VMG provenance に記録される。

    P0-7 (opt-in): allowed_projects / allowed_scopes は書き込み許可の access
    gate。引数はサーバー側の許可範囲をさらに絞り込む。どれも設定されなければ従来どおり無条件に保存する。許可外の
    project/scope への書き込みは POLICY_DENIED で拒否する。
    """

    def action() -> dict[str, Any]:
        payload = _observation_payload(title, content, type, project, scope, topic_key,
                                       session_id, metadata, principal=principal,
                                       source_class=source_class)
        eff_projects = _resolve_allowed_projects(allowed_projects)
        eff_scopes = _resolve_allowed_scopes(allowed_scopes)
        if policy_is_active(eff_projects, eff_scopes):
            ok, reason = admit_memory(
                payload,
                principal=principal,
                allowed_scopes=eff_scopes,
                allowed_projects=eff_projects,
            )
            if not ok:
                raise PolicyDeniedError(f"write blocked by memory policy: {reason}")
        _authorize_row(payload, Capability.WRITE)
        _authorize_session(session_id)
        record, status = _persist_observation(payload)
        _audit("save", "observation", int(record["id"]), {"status": status, "topic_key": topic_key})
        conflicts_with = _flag_consolidation_conflicts(record, status, type)
        auto_distilled: list[dict[str, Any]] = []
        if status == "created" and _CONFIG.auto_distill_on_save:
            try:
                result = distill_observation(_db(), int(record["id"]), "meta")
                auto_distilled = result.get("created", [])
                _audit("auto_distill", "observation", int(record["id"]), {"count": len(auto_distilled)})
            except Exception as exc:
                logger.warning("auto-distill failed for observation %s: %s", record["id"], exc)
        return {
            "id": record["id"],
            "status": status,
            "observation": _write_view(record),
            "auto_distilled": [{"id": d["id"], "level": d.get("distillation_level")} for d in auto_distilled],
            "conflicts_with": conflicts_with,
        }

    return _envelope(Capability.WRITE, action)


@mcp.tool
def erinys_get(
    id: int,
    intended_use: str = "context",
) -> dict:
    """Get a single observation by ID (full content, untruncated)."""
    return _envelope(Capability.READ,
        lambda: {
            "observation": screen_observation(
                _checked_record(id, Capability.READ), intended_use,
            )
        }
    )


def _lineage_node(record: dict[str, Any]) -> dict[str, Any]:
    """observation から系譜表示用の1ノードを抽出する。"""
    meta = record.get("metadata") or {}
    prov = meta.get("provenance") if isinstance(meta, dict) else None
    prov = prov if isinstance(prov, dict) else {}
    parents = prov.get("parents") or []
    if not parents and record.get("distilled_from") is not None:
        parents = [int(record["distilled_from"])]  # legacy 単一親フォールバック
    return {
        "id": int(record["id"]),
        "title": record.get("title"),
        "derived_via": prov.get("derived_via"),
        "principal": prov.get("principal"),
        "source": prov.get("source") or record.get("source"),
        "recorded_at": prov.get("recorded_at"),
        "parents": [int(p) for p in parents],
    }


@mcp.tool
def erinys_lineage(
    id: int,
    max_depth: int = 10,
) -> dict:
    """VMG Provenance Visibility: 記憶の出自系譜を祖先方向に辿って返す。

    各ノードの provenance.parents(無ければ distilled_from)を辿り、
    どの記憶からどう派生したかの lineage-complete な鎖を構成する。
    """

    def action() -> dict[str, Any]:
        # root が存在しなければ NOT_FOUND(欠落を健全扱いしない)。親欠落のみ許容。
        root = _checked_record(int(id), Capability.READ)
        cap = max(1, min(int(max_depth), 100))  # 暴走防止に上限
        chain: list[dict[str, Any]] = []
        seen: set[int] = set()
        root_node = _lineage_node(root)
        root_node["depth"] = 0
        chain.append(root_node)
        seen.add(int(id))
        frontier = list(root_node["parents"])
        depth = 1
        while frontier and depth < cap:
            nxt: list[int] = []
            for oid in frontier:
                if oid in seen:
                    continue
                seen.add(oid)
                try:
                    node = _lineage_node(_checked_record(oid, Capability.READ))
                except LookupError:
                    chain.append({"id": oid, "missing": True})
                    continue
                node["depth"] = depth
                chain.append(node)
                nxt.extend(p for p in node["parents"] if p not in seen)
            frontier = nxt
            depth += 1
        return {"id": int(id), "lineage": chain, "depth_reached": depth}

    return _envelope(Capability.READ, action)


@mcp.tool
def erinys_update(
    id: int,
    title: str | None = None,
    content: str | None = None,
    type: str | None = None,
    project: str | None = None,
    scope: str | None = None,
    metadata: dict | None = None,
) -> dict:
    """Update an existing observation. Only provided fields are changed."""

    def action() -> dict[str, Any]:
        current = _checked_record(id, Capability.WRITE)
        fields: dict[str, object] = {}
        if title is not None:
            _validate_title(title)
            fields["title"] = _redact_text(title)
        if content is not None:
            _validate_content(content)
            fields["content"] = _redact_text(content)
        if type is not None:
            _validate_type(type)
            anti, pattern = _infer_flags(type)
            fields["type"] = type
            fields["is_anti_pattern"] = anti
            fields["is_pattern"] = pattern
        if project is not None:
            fields["project"] = project
        if scope is not None:
            _validate_scope(scope)
            fields["scope"] = scope
        if metadata is not None:
            merged = _caller_metadata(metadata)
            old_meta = current.get("metadata")
            if isinstance(old_meta, dict):
                for key in SERVER_CONTROLLED_METADATA:
                    if key in old_meta:
                        merged[key] = old_meta[key]
            fields["metadata"] = merged
        _authorize_row({**current, **fields}, Capability.WRITE)
        if any(fields.get(k, current.get(k)) != current.get(k) for k in ("scope", "project")):
            _authorize_row(current, Capability.READ)
        update_observation(_db(), id, fields)
        record = _fetch_observation(id)
        _audit("update", "observation", id, {"fields": sorted(fields)})
        return {"id": id, "observation": _write_view(record)}

    return _envelope(Capability.WRITE, action)


@mcp.tool
def erinys_delete(
    id: int,
) -> dict:
    """Delete an observation and cascade dependent rows via FK rules."""

    def action() -> dict[str, Any]:
        _checked_record(id, Capability.DELETE)
        cascaded = _count_cascade_targets(id)
        delete_observation_with_embedding(_db(), id)
        _audit("delete", "observation", id, cascaded)
        return {"id": id, "deleted": True, "cascaded": cascaded}

    return _envelope(Capability.DELETE, action)


def _membership_test(obs_ids: list[int]) -> dict[str, int]:
    """与えた id 群が全 DB substrate に残っていないか数える(Verified Forgetting の証明)。

    すべて 0 なら DB 内のどの substrate からも当該 rowid が復元不能であることを実証する。
    注(正直な限界): observations_fts は contentless FTS5 で、ここは rowid 在席を測る。
    削除トリガが正常なら observations=0 と連動して 0 になる(観測=0 がトリガ発火を含意)。
    トリガ破損や事前の index ドリフトによる用語レベルの残骸検出は対象外(別の整合監査)。
    """
    db = _db()
    placeholders = ",".join("?" * len(obs_ids))
    pairs = {
        "observations": (f"SELECT COUNT(*) FROM observations WHERE id IN ({placeholders})", obs_ids),
        "vec_observations": (f"SELECT COUNT(*) FROM vec_observations WHERE rowid IN ({placeholders})", obs_ids),
        "observations_fts": (f"SELECT COUNT(*) FROM observations_fts WHERE rowid IN ({placeholders})", obs_ids),
        "edges": (f"SELECT COUNT(*) FROM edges WHERE source_id IN ({placeholders}) "
                  f"OR target_id IN ({placeholders})", obs_ids + obs_ids),
        "collisions": (f"SELECT COUNT(*) FROM collisions WHERE source_a IN ({placeholders}) "
                       f"OR source_b IN ({placeholders})", obs_ids + obs_ids),
        "memory_uses": (f"SELECT COUNT(*) FROM memory_uses WHERE observation_id IN ({placeholders})", obs_ids),
    }
    result: dict[str, int] = {}
    for name, (sql, params) in pairs.items():
        row = db.execute(sql, params).fetchone()
        result[name] = int(row[0]) if row is not None else 0
    return result


# 子の探索: distilled_from 列 OR provenance.parents(JSON)に cur を含む行。
# distilled だけでなく supersede/collide 等 provenance 由来の派生も漏らさない。
_CHILDREN_SQL = (
    "SELECT id FROM observations WHERE distilled_from = ?1 "
    "OR (metadata IS NOT NULL AND json_valid(metadata) "
    "AND EXISTS (SELECT 1 FROM json_each(metadata, '$.provenance.parents') je "
    "WHERE je.value = ?1))"
)


def _forget_closure(obs_id: int) -> list[int]:
    """target と全派生子孫を、削除安全な順(子→親=leaf first)で返す。

    distilled_from は NO ACTION FK のため、親を消すには子を先に消す必要がある。
    forgetting は派生物にも伝播せねば情報が子に残る(VMG)ので子孫ごと忘れる。
    再帰でなく反復 post-order DFS(深い連鎖でも RecursionError しない)。
    """
    db = _db()
    order: list[int] = []
    seen: set[int] = set()
    stack: list[tuple[int, bool]] = [(int(obs_id), False)]
    while stack:
        node, processed = stack.pop()
        if processed:
            order.append(node)  # 子孫を先に append 済み → leaf first
            continue
        if node in seen:
            continue
        seen.add(node)
        stack.append((node, True))
        for row in db.execute(_CHILDREN_SQL, [node]).fetchall():
            cid = int(row[0])
            if cid not in seen:
                stack.append((cid, False))
    return order


def _delete_closure(ids_leaf_first: list[int]) -> None:
    """closure を単一トランザクションで削除。外部からの superseded_by 参照は NULL 化。"""
    db = _db()
    placeholders = ",".join("?" * len(ids_leaf_first))
    db.execute("BEGIN IMMEDIATE")
    try:
        # closure 外の行が closure を superseded_by で指していれば dangling になるため NULL 化
        db.execute(
            f"UPDATE observations SET superseded_by = NULL "
            f"WHERE superseded_by IN ({placeholders}) AND id NOT IN ({placeholders})",
            ids_leaf_first + ids_leaf_first,
        )
        for oid in ids_leaf_first:
            db.execute("DELETE FROM vec_observations WHERE rowid = ?", [oid])
            db.execute("DELETE FROM observations WHERE id = ?", [oid])  # FTS/edges/collisions 連動
        db.commit()
    except Exception:
        db.rollback()
        raise


@mcp.tool
def erinys_forget(
    id: int,
    dry_run: bool = True,
) -> dict:
    """VMG Verified Forgetting: 観測とその distilled 派生物を全 DB substrate から
    削除し、不在を membership test で実証する。

    forgetting は派生物に伝播する: distilled 子孫を含む closure ごと忘れる
    (子に親の情報が残るのを防ぐ)。closure を leaf-first で単一Txで削除し、
    observations/vec/FTS(トリガ)/edges/collisions(CASCADE) を消す。
    erinys_delete と違い、子を持つ親も忘れられる(NO ACTION FK を closure で解消)。
    dry_run(既定)では削除せず closure と現在の在席のみ返す。

    範囲外(正直な明示): Obsidian 書庫は次回 export の orphan 掃除で遅延除去、
    .bak バックアップは復元用に設計上保持するため、この DB 検証の対象外。
    """

    def action() -> dict[str, Any]:
        _checked_record(id, Capability.DELETE)  # 不在は NOT_FOUND（存在しない記憶を forget しない）
        closure = _forget_closure(id)
        for obs_id in closure:
            _checked_record(obs_id, Capability.DELETE)
        if dry_run:
            return {"id": id, "dry_run": True, "closure": closure,
                    "closure_size": len(closure), "present": _membership_test(closure)}
        _delete_closure(closure)
        residual = _membership_test(closure)
        complete = all(v == 0 for v in residual.values())
        _audit("forget", "observation", id,
               {"closure": closure, "residual": residual, "complete": complete})
        return {
            "id": id, "forgotten": True, "complete": complete,
            "closure": closure, "closure_size": len(closure), "residual": residual,
            "external_substrates": {
                "obsidian_vault": "次回 export の orphan 掃除で除去(遅延・DB外)",
                "db_backups": "復元用に設計上保持(.bak は forget 対象外・DB外)",
            },
        }

    return _envelope(Capability.DELETE, action)


@mcp.tool
def erinys_search(
    query: str,
    project: str | None = None,
    limit: int = 10,
    include_anti_patterns: bool = True,
    include_distilled: bool = True,
    metadata_filter: dict | None = None,
    allowed_projects: list[str] | None = None,
    allowed_scopes: list[str] | None = None,
    principal: str | None = None,
    intended_use: str = "context",
) -> dict:
    """RRF hybrid search (FTS5 keyword + vector similarity).

    P0-7 (opt-in): allowed_projects / allowed_scopes は取得許可の access gate。
    引数ではサーバー側の制限を緩められない。許可外の行は結果から除外する。どれも設定されなければ従来どおり全件返す。
    """

    def action() -> dict[str, Any]:
        results = _search_results(
            query, project, limit, include_anti_patterns, include_distilled, metadata_filter, intended_use,
        )
        eff_projects = _resolve_allowed_projects(allowed_projects)
        eff_scopes = _resolve_allowed_scopes(allowed_scopes)
        if policy_is_active(eff_projects, eff_scopes):
            results = retrieve_policy(
                results,
                principal=principal,
                allowed_projects=eff_projects,
                allowed_scopes=eff_scopes,
            )
        results = [row for row in results if _visible(row)]
        _record_claim_shadow(query, project, results, intended_use)
        if _CONFIG.experience_boost_enabled and results:
            results = apply_experience_boost(
                results, experience_stats(_db(), [int(row["id"]) for row in results]),
            )
        results = screen_observations(results, intended_use)
        _audit("search", "observation", None, {
            "query": query, "count": len(results), "project": project,
            "blocked": blocked_count(results), "intended_use": intended_use,
        })
        return {
            "query": query, "results": results,
            "answerability": assess_answerability(query, results),
        }

    return _envelope(Capability.READ, action)


@mcp.tool
def erinys_save_prompt(
    content: str,
    project: str | None = None,
    session_id: str | None = None,
) -> dict:
    """Save a user prompt to track intent and goals."""

    def action() -> dict[str, Any]:
        _authorize_row({"project": project, "scope": "project"}, Capability.WRITE)
        _authorize_session(session_id)
        prompt = _save_prompt_record(content, project, session_id)
        _audit("save_prompt", "prompt", int(prompt["id"]), {"project": project, "session_id": session_id})
        return {"prompt": prompt}

    return _envelope(Capability.WRITE, action)


@mcp.tool
def erinys_session_start(
    id: str,
    project: str,
    directory: str | None = None,
) -> dict:
    """Start a new session."""

    def action() -> dict[str, Any]:
        _authorize_session(id)
        authorize_project(_request_context(), project, "project", Capability.WRITE)
        session = start_session(_db(), id, project, directory)
        _audit("session_start", "session", None, {"id": id, "project": project})
        return {"session": session}

    return _envelope(Capability.WRITE, action)


@mcp.tool
def erinys_session_end(
    id: str,
    summary: str | None = None,
) -> dict:
    """End a session with optional summary."""

    def action() -> dict[str, Any]:
        _authorize_session(id)
        session = end_session(_db(), id, _redact_text(summary) if summary else None)
        _audit("session_end", "session", None, {"id": id})
        return {"session": session}

    return _envelope(Capability.WRITE, action)


@mcp.tool
def erinys_session_summary(
    content: str,
    project: str,
    session_id: str | None = None,
) -> dict:
    """Save comprehensive end-of-session summary (Goal/Discoveries/Accomplished)."""

    def action() -> dict[str, Any]:
        _validate_content(content)
        _authorize_session(session_id)
        authorize_project(_request_context(), project, "project", Capability.WRITE)
        summary = save_session_summary(_db(), _redact_text(content), project, session_id)
        _audit("session_summary", "observation", int(summary["id"]), {"project": project, "session_id": session_id})
        return {"summary": _normalize_observation(summary)}

    return _envelope(Capability.WRITE, action)


@mcp.tool
def erinys_recall(
    project: str | None = None,
    limit: int = 10,
    intended_use: str = "context",
) -> dict:
    """Recall recent observations for context."""

    def action() -> dict[str, Any]:
        observations = _recent_observations(project, limit, intended_use)
        _audit("recall", "observation", None, {
            "count": len(observations), "project": project,
            "blocked": blocked_count(observations), "intended_use": intended_use,
        })
        return {"observations": observations}

    return _envelope(Capability.READ, action)


@mcp.tool
def erinys_context(
    project: str,
    limit: int = 20,
    intended_use: str = "context",
) -> dict:
    """Get recent session context for a project."""

    def action() -> dict[str, Any]:
        authorize_project(_request_context(), project, "project", Capability.READ)
        sessions = get_recent_sessions(_db(), project, _validate_limit(limit))
        sessions = _screen_session_observations(sessions, intended_use)
        observations = _recent_observations(project, min(limit, 10), intended_use)
        _audit("context", "session", None, {"project": project, "session_count": len(sessions)})
        return {"project": project, "sessions": sessions, "observations": observations}

    return _envelope(Capability.READ, action)


@mcp.tool
def erinys_export(
    project: str | None = None,
    format: str = "markdown",
) -> dict:
    """Export observations as markdown payload (Obsidian-compatible [[wikilinks]])."""

    def action() -> dict[str, Any]:
        if format != "markdown":
            raise ValueError("only markdown export is supported")
        payload = _render_markdown_export(project)
        _audit("export", "observation", None, {"project": project, "format": format})
        return {"format": format, "content": payload}

    return _envelope(Capability.EXPORT, action)


@mcp.tool
def erinys_backup(
    path: str | None = None,
) -> dict:
    """Create a consistent SQLite backup and return backup metadata."""

    def action() -> dict[str, Any]:
        backup = _backup_database(path)
        _audit("backup", "observation", None, {"path": backup["path"]})
        return backup

    return _envelope(Capability.EXPORT, action, whole_db=True)


@mcp.tool
def erinys_stats(
    project: str | None = None,
) -> dict:
    """Database statistics: observation count, project breakdown, health."""

    def action() -> dict[str, Any]:
        if project is None:
            total_row = _db().execute("SELECT COUNT(*) AS count FROM observations").fetchone()
            project_rows = _db().execute(
                """
                SELECT COALESCE(project, '__NULL__') AS project_name, COUNT(*) AS count
                FROM observations
                GROUP BY COALESCE(project, '__NULL__')
                ORDER BY count DESC
                """
            ).fetchall()
        else:
            total_row = _db().execute(
                "SELECT COUNT(*) AS count FROM observations WHERE project = ?",
                [project],
            ).fetchone()
            project_rows = _db().execute(
                "SELECT ? AS project_name, COUNT(*) AS count FROM observations WHERE project = ?",
                [project, project],
            ).fetchall()
        stats = {
            "project": project,
            "observation_count": int(total_row["count"]) if total_row is not None else 0,
            "session_count": int(_db().execute("SELECT COUNT(*) AS count FROM sessions").fetchone()["count"]),
            "edge_count": int(_db().execute("SELECT COUNT(*) AS count FROM edges").fetchone()["count"]),
            "collision_count": int(_db().execute("SELECT COUNT(*) AS count FROM collisions").fetchone()["count"]),
            "prompt_count": int(_db().execute("SELECT COUNT(*) AS count FROM prompts").fetchone()["count"]),
            "projects": [{row["project_name"]: row["count"]} for row in project_rows],
            "vector_health": _vector_health(),
        }
        if _db_path() != ":memory:":
            db_file = Path(_db_path()).expanduser()
            stats["db_size_bytes"] = db_file.stat().st_size if db_file.exists() else 0
        _audit("stats", "observation", None, {"project": project})
        return stats

    return _envelope(Capability.READ, action, whole_db=True)


@mcp.tool
def erinys_link(
    source_id: int,
    target_id: int,
    relation: str,
    weight: float = 1.0,
) -> dict:
    """Create typed edge between observations."""

    def action() -> dict[str, Any]:
        _validate_relation(relation)
        _checked_record(source_id, Capability.WRITE)
        _checked_record(target_id, Capability.WRITE)
        edge = create_edge(_db(), source_id, target_id, relation, weight)
        _audit("link", "edge", int(edge["id"]), {"relation": relation})
        return {"edge": edge}

    return _envelope(Capability.WRITE, action)


@mcp.tool
def erinys_traverse(
    start_id: int,
    max_depth: int = 2,
    relation_filter: list[str] | None = None,
) -> dict:
    """Traverse graph from a starting observation."""

    def action() -> dict[str, Any]:
        if relation_filter:
            for relation in relation_filter:
                _validate_relation(relation)
        graph = traverse(_db(), start_id, max_depth, relation_filter)
        _audit("traverse", "observation", start_id, {"max_depth": max_depth})
        return graph

    return _envelope(Capability.TRAVERSE, action, whole_db=True)


@mcp.tool
def erinys_backfill(
    run_key: str,
    items: list[dict[str, object]],
    mode: str = "plan",
    expected_plan_digest: str | None = None,
    repair_temporal_projection: bool = False,
) -> dict:
    """Plan or apply bounded historical records with event-ledger idempotency."""
    return _envelope(Capability.BACKFILL, lambda: _run_mcp_backfill(
        run_key, items, mode, expected_plan_digest,
        repair_temporal_projection,
    ))


def _run_mcp_backfill(
    run_key: str, items: list[dict[str, object]], mode: str,
    expected_plan_digest: str | None, repair: bool,
) -> dict[str, object]:
    request = _backfill_request(
        run_key, items, mode, expected_plan_digest, repair,
    )
    for item in request.items:
        authorize_project(_request_context(), item.project, item.scope, Capability.BACKFILL)
    service = _backfill_service()
    return (
        service.apply(request)
        if request.mode is BackfillMode.APPLY
        else service.plan(request)
    )


def _retention_protected(record: Mapping[str, object]) -> bool:
    metadata = record.get("metadata")
    values = metadata if isinstance(metadata, Mapping) else {}
    risk = str(values.get("risk_class", "LOW"))
    return bool(
        values.get("legal_retention")
        or values.get("historical_value")
        or risk in {"HIGH", "CRITICAL"}
    )


def _prune_assessment(
    record: dict[str, Any], threshold: float,
) -> dict[str, Any] | None:
    strength = _prune_strength(record)
    if strength >= threshold:
        return None
    protected = _retention_protected(record) or has_credited_win(_db(), int(record["id"]))
    return {
        **record, "effective_strength": strength,
        "retention_protected": protected, "would_prune": not protected,
    }


def _prune_strength(record: Mapping[str, Any]) -> float:
    return current_strength(
        float(record["base_strength"]),
        record["created_at"],
        record.get("last_accessed"),
        int(record["access_count"]),
    )


@mcp.tool
def erinys_prune(
    threshold: float = 0.1,
    dry_run: bool = True,
) -> dict:
    """Prune decayed observations below threshold."""
    return _envelope(Capability.DELETE, lambda: _prune(threshold, dry_run), whole_db=True)


def _prune(threshold: float, dry_run: bool) -> dict[str, object]:
    assessments = _prune_assessments(threshold)
    candidates = [row for row in assessments if bool(row["would_prune"])]
    protected = [row for row in assessments if bool(row["retention_protected"])]
    deleted_ids = _delete_prune_candidates(candidates, dry_run)
    detail = {
        "threshold": threshold, "count": len(candidates),
        "protected": len(protected), "dry_run": dry_run,
    }
    _audit("prune", "observation", None, detail)
    return {
        "threshold": threshold, "dry_run": dry_run,
        "candidates": candidates, "protected": protected,
        "deleted_ids": deleted_ids,
    }


def _prune_assessments(threshold: float) -> list[dict[str, Any]]:
    rows = _db().execute("SELECT * FROM observations").fetchall()
    return [
        assessment for row in rows
        if (assessment := _prune_assessment(
            _normalize_observation(row), threshold,
        )) is not None
    ]


def _delete_prune_candidates(
    candidates: list[dict[str, Any]],
    dry_run: bool,
) -> list[int]:
    if dry_run:
        return []
    ids = [int(record["id"]) for record in candidates]
    for obs_id in ids:
        delete_observation_with_embedding(_db(), obs_id)
    return ids


@mcp.tool
def erinys_batch_save(
    items: list[dict],
    auto_link: bool = True,
) -> dict:
    """Bulk-add observations with automatic similarity linking."""

    def action() -> dict[str, Any]:
        if not items:
            raise ValueError("items must not be empty")
        payloads: list[dict[str, object]] = []
        contents: list[str] = []
        for item in items:
            if "title" not in item or "content" not in item:
                raise ValueError("each batch item must include title and content")
            payload = _observation_payload(
                str(item["title"]),
                str(item["content"]),
                str(item.get("type", "manual")),
                item.get("project"),
                str(item.get("scope", "project")),
                item.get("topic_key"),
                item.get("session_id"),
                item.get("metadata"),
                principal=item.get("principal"),
                derived_via="batch_save",
                source_class=item.get("source_class"),
            )
            _authorize_row(payload, Capability.WRITE)
            _authorize_session(item.get("session_id"))
            payloads.append(payload)
            contents.append(str(payload["content"]))
        embeddings = _embedding().embed_batch(contents)
        created: list[dict[str, Any]] = []
        for payload, vector in zip(payloads, embeddings):
            record, status = _persist_observation(payload, embedding=vector)
            _flag_consolidation_conflicts(record, status, str(payload.get("type", "")))
            created.append(record)
        edges = _auto_link(created, embeddings) if auto_link else []
        _audit("batch_save", "observation", None, {"count": len(created), "auto_link": auto_link, "edges": len(edges)})
        return {"observations": [_write_view(row) for row in created], "edges": edges}

    return _envelope(Capability.WRITE, action)


@mcp.tool
def erinys_reinforce(
    observation_id: int,
) -> dict:
    """Reinforce an observation by updating access_count and last_accessed."""

    def action() -> dict[str, Any]:
        record = _checked_record(observation_id, Capability.WRITE)
        update_observation(
            _db(),
            observation_id,
            {
                "access_count": int(record["access_count"]) + 1,
                "last_accessed": _now(),
            },
        )
        updated = _fetch_observation(observation_id)
        updated["effective_strength"] = current_strength(
            float(updated["base_strength"]),
            updated["created_at"],
            updated.get("last_accessed"),
            int(updated["access_count"]),
        )
        _audit("reinforce", "observation", observation_id, {"access_count": updated["access_count"]})
        return {"observation": _write_view(updated)}

    return _envelope(Capability.WRITE, action)


@mcp.tool
def erinys_use(
    observation_ids: list[int],
    task_key: str,
    usage: str,
    session_id: str | None = None,
) -> dict:
    """Declare which memories a task's decision relied on (experience ledger).

    Call this when a memory actually shapes a decision, before the outcome is
    known. Being returned by a search does not count as use. Uses are closed
    once the task has an outcome, so credit cannot be claimed after the fact.
    """

    def action() -> dict[str, Any]:
        for obs_id in observation_ids:
            _checked_record(obs_id, Capability.WRITE)
        _authorize_session(session_id)
        result = record_uses(_db(), observation_ids, task_key, usage, session_id, _now())
        _audit("use", "task", None, {
            "task_key": result["task_key"], "recorded": result["recorded"],
        })
        return result

    return _envelope(Capability.WRITE, action)


@mcp.tool
def erinys_outcome(
    task_key: str,
    status: str,
    verified_by: list[str] | None = None,
    attributions: dict[str, float] | None = None,
) -> dict:
    """Record a task's verified outcome against its declared memory uses.

    status: POSITIVE / NEGATIVE / MIXED / UNKNOWN. One outcome per task.
    verified_by: what checked the outcome (test run, verifier receipt, ...).
    attributions: {observation_id: confidence 0..1} for memories that caused
    the outcome. Fail-closed: a memory is credited only with an explicit
    attribution >= 0.7 AND a non-empty verified_by. Unlisted memories stay
    UNRESOLVED and earn nothing.
    """

    def action() -> dict[str, Any]:
        result = record_outcome(_db(), task_key, status, verified_by, attributions, _now())
        _audit("outcome", "task", None, {
            "task_key": result["task_key"], "outcome_status": result["outcome_status"],
            "credited": result["credited"], "verified": result["verified"],
        })
        return result

    return _envelope(Capability.WRITE, action, whole_db=True)


def _experience_entries(
    tier: str | None, project: str | None, limit: int,
) -> tuple[list[dict[str, Any]], dict[str, int]]:
    stats = experience_stats(_db())
    summary: dict[str, int] = {}
    entries: list[dict[str, Any]] = []
    for obs_id, stat in stats.items():
        summary[stat["tier"]] = summary.get(stat["tier"], 0) + 1
        if tier is not None and stat["tier"] != tier:
            continue
        record = _fetch_observation(obs_id)
        if project is not None and record.get("project") != project:
            continue
        entries.append({
            "id": obs_id, "title": record["title"], "type": record["type"],
            "project": record.get("project"), "valid_until": record.get("valid_until"),
            **stat,
        })
    entries.sort(key=lambda item: (item["score"], item["wins"], item["uses"]), reverse=True)
    return entries[:limit], summary


@mcp.tool
def erinys_experience(
    tier: str | None = None,
    project: str | None = None,
    task_key: str | None = None,
    limit: int = 50,
) -> dict:
    """Report what memory has earned from verified outcomes (experience layer).

    tier filter: proven (>=3 credited wins, 0 losses) / tested / disputed
    (>=2 credited losses outnumbering wins) / untested (declared uses only).
    Tiers are derived from the ledger on every call, never stored.
    task_key: return that task's raw ledger rows instead.
    """

    def action() -> dict[str, Any]:
        if task_key is not None:
            return {"task_key": task_key, "ledger": task_ledger(_db(), task_key)}
        if tier is not None and tier not in {"proven", "tested", "disputed", "untested"}:
            raise ValueError(f"invalid tier: {tier}")
        entries, summary = _experience_entries(tier, project, max(1, int(limit)))
        return {"tier": tier, "project": project, "summary": summary, "memories": entries}

    return _envelope(Capability.READ, action, whole_db=True)


@mcp.tool
def erinys_conflict_check(
    observation_id: int,
) -> dict:
    """Detect contradicting observations."""

    def action() -> dict[str, Any]:
        projects = _resolve_allowed_projects(None)
        scopes = _resolve_allowed_scopes(None)
        source = _checked_record(observation_id, Capability.READ)
        if not retrieve_policy([source], allowed_projects=projects, allowed_scopes=scopes):
            raise PolicyDeniedError("conflict source outside the configured policy")
        conflicts = [
            hit for hit in conflict_check(_db(), observation_id)
            if _visible(hit["observation"])
        ]
        _audit("conflict_check", "observation", observation_id, {"count": len(conflicts)})
        return {"observation_id": observation_id, "conflicts": conflicts}

    return _envelope(Capability.READ, action)


@mcp.tool
def erinys_supersede(
    old_id: int,
    new_content: str,
    reason: str,
) -> dict:
    """Supersede an old observation with updated fact."""

    def action() -> dict[str, Any]:
        _validate_content(new_content)
        _checked_record(old_id, Capability.WRITE)
        result = supersede_observation(_db(), old_id, _redact_text(new_content), reason)
        _audit("supersede", "observation", old_id, {"new_id": result["new"]["id"], "reason": reason})
        return result

    return _envelope(Capability.WRITE, action)


@mcp.tool
def erinys_timeline(
    query: str,
    as_of: str | None = None,
) -> dict:
    """Query facts valid at a specific point in time."""

    def action() -> dict[str, Any]:
        results = query_as_of(_db(), query, as_of, limit=_CONFIG.default_search_limit)
        _audit("timeline", "observation", None, {"query": query, "as_of": as_of, "count": len(results)})
        return {"query": query, "as_of": as_of or _now().isoformat(), "results": results}

    return _envelope(Capability.READ, action, whole_db=True)


@mcp.tool
def erinys_collide(
    obs_a_id: int,
    obs_b_id: int,
) -> dict:
    """Manually collide two observations to generate insight."""

    def action() -> dict[str, Any]:
        _checked_record(obs_a_id, Capability.WRITE)
        _checked_record(obs_b_id, Capability.WRITE)
        existing = get_collision(_db(), obs_a_id, obs_b_id)
        if existing is not None:
            return {"created": False, "collision": existing}
        obs_a = _fetch_observation(obs_a_id)
        obs_b = _fetch_observation(obs_b_id)
        insight = _COLLIDER.collide(_db(), obs_a, obs_b)
        if insight is None:
            return {"created": False, "collision": None}
        collision = save_collision(_db(), obs_a_id, obs_b_id, insight, pair_similarity(_db(), obs_a_id, obs_b_id))
        _audit("collide", "observation", None, {"source_a": obs_a_id, "source_b": obs_b_id})
        return {"created": True, "collision": collision}

    return _envelope(Capability.WRITE, action)


@mcp.tool
def erinys_dream(
    max_collisions: int = 10,
) -> dict:
    """Run Dream Cycle: batch collision of candidate memory pairs."""

    def action() -> dict[str, Any]:
        collisions = _COLLIDER.dream_cycle(_db(), max_collisions=max_collisions)
        _audit("dream", "observation", None, {"count": len(collisions)})
        return {"collisions": collisions}

    return _envelope(Capability.WRITE, action, whole_db=True)


@mcp.tool
def erinys_distill(
    observation_id: int,
    level: str = "abstract",
) -> dict:
    """Distill observation to higher abstraction level."""

    def action() -> dict[str, Any]:
        if level not in VALID_DISTILLATION_LEVELS:
            raise ValueError(f"invalid distillation level: {level}")
        _checked_record(observation_id, Capability.WRITE)
        result = distill_observation(_db(), observation_id, level)
        _audit("distill", "observation", observation_id, {"level": level, "count": len(result['created'])})
        return result

    return _envelope(Capability.WRITE, action)


@mcp.tool
def erinys_eval(
    project: str | None = None,
) -> dict:
    """Self-evaluate memory quality (LOCOMO-inspired metrics)."""

    def action() -> dict[str, Any]:
        metrics = _evaluation_metrics(project)
        _audit("eval", "observation", None, {"project": project, "score": metrics["score"]})
        return metrics

    return _envelope(Capability.READ, action, whole_db=True)


def main() -> None:
    """Console script entry point."""
    mcp.run()


if __name__ == "__main__":
    mcp.run()

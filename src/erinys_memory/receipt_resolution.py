"""保存済みの会話から、検索時だけ同じ案件の訂正を反映する。"""
import json
import re
import sqlite3
from datetime import datetime, timedelta, timezone

from .preference_extract import direct_statement, extract_preferences, human_input

_NAME = re.compile(r"([a-z][a-z0-9-]{2,})\s*は\s*([a-z][a-z0-9-]+)の方[。！!]*", re.I)
_LONG = re.compile(r"もっと長く|長めに|長くして")
_SHORT = re.compile(r"(?:なが[ぁあー]+|長すぎる?|もっと短く|短めにして)[。！!]*")
_WRITING = re.compile(r"ポスト|投稿|文章|原稿|下書き|記事")
_LENGTH_QUERY = re.compile(r"長さ|長め|短め|長く|短く|文字数|文量|分量|長文|短文")


def _session(row):
    raw = row.get("metadata")
    try:
        meta = json.loads(raw) if isinstance(raw, str) else raw
    except ValueError:
        return None
    if isinstance(meta, dict) and meta.get("schema") == "ha-memory-receipt-v1":
        sid = meta.get("session_id")
        if isinstance(sid, str) and sid:
            return row.get("project"), row.get("scope"), sid
    return None


def _context(content: str) -> str:
    head, sep, _ = content.partition("\n\nOptions:")
    return human_input(head[11:]) if sep and head.startswith("Context:\n- ") else ""


def _topics(text: str) -> set[str]:
    return set(re.findall(r"[a-z][a-z0-9-]{3,}", text.lower()))


def separate_sources(row):
    """旧保存形式の混在欄を本人の決定として提示しない。原本は維持する。"""
    if not _session(row):
        return row
    text = row["content"]
    user = _context(text)
    if not text.startswith("Context:\n- ") or "\n\nOptions:" not in text or "\n\nDecision:\n- " not in text:
        return row
    decision = text.split("\n\nDecision:\n- ", 1)[1].partition("\n\nWhy:")[0]
    if decision != "Not observed" and (decision != user or not direct_statement(user)):
        text = text.replace("\n\nDecision:\n", "\n\n旧記録（AI発言を含む可能性・承認未確認）:\n", 1)
    title = row.get("title")
    if title == "Preference and constraint receipt" and not extract_preferences(user):
        title = "Conversation receipt"
    context = user or "本人発言なし"
    rest = text.partition("\n\nOptions:")[2]
    return {**row, "title": title, "content": f"Context:\n- {context}\n\nOptions:{rest}"}


def _created(value):
    stamp = value if isinstance(value, datetime) else datetime.fromisoformat(value.replace("Z", "+00:00"))
    return stamp if stamp.tzinfo else stamp.replace(tzinfo=timezone.utc)


def _replacement(old, later, query):
    original = _context(old["content"])
    if not original:
        return None
    previous = original
    result = None
    for row in later:
        user = _context(row["content"])
        if direct_statement(user) and not re.search(r"今回|今日だけ|一時的|この件だけ", user):
            if match := _NAME.fullmatch(user):
                name, choice = match.groups()
                phrase = rf"\b{name}\s+{choice}\b"
                if (name.lower() in query.lower()
                        and re.search(rf"\b{name}\s+[a-z]", old["content"], re.I)
                        and not re.search(phrase, old["content"], re.I)):
                    result = row
            elif _LONG.search(user) and _topics(user) & _topics(original):
                result = None
            elif (_SHORT.fullmatch(user) and _LONG.search(original)
                  and direct_statement(original) and _WRITING.search(previous)
                  and _LENGTH_QUERY.search(query)
                  and _topics(original) & _topics(previous) & _topics(query)):
                result = row
        previous = user
    return result


def resolve_receipts(db: sqlite3.Connection, ranked, query: str, clauses, params):
    """同じ可視条件で後続を一括取得。別案件、過去の検索、曖昧な訂正には適用しない。"""
    targets = {}
    for row in ranked:
        key = _session(row)
        if key and _topics(query) & _topics(row["content"]):
            targets[row["id"]] = key
    if not targets:
        return {}
    sessions = sorted({key[2] for key in targets.values()})
    slots = ",".join("?" for _ in sessions)
    where = " AND ".join(["o.id > ?", "o.id <= ?",
                          f"CASE WHEN json_valid(o.metadata) THEN json_extract(o.metadata,'$.session_id') END IN ({slots})", *clauses])
    records = db.execute(f"SELECT o.* FROM observations o WHERE {where} ORDER BY o.id LIMIT 2000",
                         [min(targets), max(targets) + 2000, *sessions, *params])
    groups = {}
    for record in records:
        row = dict(record)
        if key := _session(row):
            groups.setdefault(key, []).append(row)
    changes = {}
    for old in ranked:
        if old["id"] not in targets:
            continue
        start = _created(old["created_at"])
        later = (r for r in groups.get(targets[old["id"]], [])
                 if r["id"] > old["id"] and timedelta(0) <
                 _created(r["created_at"]) - start <= timedelta(hours=4))
        if new := _replacement(old, later, query):
            changes[old["id"]] = new
    return changes

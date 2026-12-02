"""漢字・カタカナの部分一致を、全件走査ではなく 2 文字組の索引で引く。

題・本文の漢字・カタカナの連なりを 1 文字ずつずらした 2 文字の組に分け、
FTS5 の表 ``cjk_bg`` へ入れる。語 t は「t の 2 文字組を順に並べた句」で引く。
連なりの境目には区切りの語 ``zz`` を挟むので、連なりをまたいだ見せかけの一致は起きない。

書き込みとのずれは、SQL だけの trigger で変わった id を ``cjk_bg_dirty`` に記して防ぐ。
古いコードの常駐が書き込んでも記される。検索は書き込まず、記された id だけは
呼び出し側が全件走査と同じ ``instr`` で点数を出す。掃除は ``drain`` で、書き込みの
トランザクションの中でだけ行う。

既存の DB へは ``python -m erinys_memory.cjk_index build`` で明示して作る。
撤去は ``rollback``、有無と記された行の数は ``status``。
"""
from __future__ import annotations

import re
import sys

from ._sqlite import sqlite3

RUN = re.compile(r"[㐀-鿿゠-ヿ]+")
SEP = "zz"
# 範囲には入るが FTS5(unicode61)が区切り文字と見なす字。これを含む語は索引で引けない
_UNINDEXABLE = re.compile(r"[䷀-䷿]")
DRAIN_LIMIT = 200

_DDL = (
    "CREATE VIRTUAL TABLE cjk_bg USING fts5(title, content, "
    "tokenize = \"unicode61 remove_diacritics 0 tokenchars '゠・'\")",
    "CREATE TABLE cjk_bg_dirty (id INTEGER PRIMARY KEY)",
    "CREATE TRIGGER obs_cjk_ai AFTER INSERT ON observations BEGIN "
    "INSERT OR IGNORE INTO cjk_bg_dirty(id) VALUES (new.id); END",
    "CREATE TRIGGER obs_cjk_au AFTER UPDATE OF title, content ON observations BEGIN "
    "INSERT OR IGNORE INTO cjk_bg_dirty(id) VALUES (old.id); "
    "INSERT OR IGNORE INTO cjk_bg_dirty(id) VALUES (new.id); END",
    "CREATE TRIGGER obs_cjk_ad AFTER DELETE ON observations BEGIN "
    "INSERT OR IGNORE INTO cjk_bg_dirty(id) VALUES (old.id); END",
)
ROLLBACK_SQL = (
    "DROP TRIGGER IF EXISTS obs_cjk_ai",
    "DROP TRIGGER IF EXISTS obs_cjk_au",
    "DROP TRIGGER IF EXISTS obs_cjk_ad",
    "DROP TABLE IF EXISTS cjk_bg_dirty",
    "DROP TABLE IF EXISTS cjk_bg",
)


def grams(text: str | None) -> str:
    """漢字・カタカナの連なりを 2 文字組の列にする。1 文字の連なりは語を含みえないので捨てる。"""
    runs = [run for run in RUN.findall(text or "") if len(run) >= 2]
    return f" {SEP} ".join(" ".join(run[i:i + 2] for i in range(len(run) - 1)) for run in runs)


def indexable(term: str) -> bool:
    return len(term) >= 2 and RUN.fullmatch(term) is not None and not _UNINDEXABLE.search(term)


def phrase(term: str) -> str:
    return " ".join(term[i:i + 2] for i in range(len(term) - 1))


def installed(db: sqlite3.Connection) -> bool:
    found = {
        row[0] for row in db.execute(
            "SELECT name FROM sqlite_master WHERE name IN ('cjk_bg', 'cjk_bg_dirty', "
            "'obs_cjk_ai', 'obs_cjk_au', 'obs_cjk_ad')"
        )
    }
    return len(found) == 5


def build(db: sqlite3.Connection) -> int:
    """索引の表と trigger を作り、全行を入れる。1 つのトランザクションで行い、呼び出し側がコミットする。

    trigger と中身を同じトランザクションで作るので、その間の書き込みは取りこぼさない。
    """
    for statement in _DDL:
        db.execute(statement)
    cursor = db.execute(
        "SELECT id, title, content FROM observations"
    )
    count = 0
    for identifier, title, content in cursor.fetchall():
        db.execute(
            "INSERT INTO cjk_bg(rowid, title, content) VALUES (?, ?, ?)",
            (identifier, grams(title), grams(content)),
        )
        count += 1
    return count


def ensure(db: sqlite3.Connection) -> None:
    """``init_db`` から呼ぶ。空の新しい DB だけは索引を作る。既存の DB へは作らない(明示の移行で作る)。"""
    if installed(db):
        drain(db)
        return
    if db.execute("SELECT 1 FROM observations LIMIT 1").fetchone() is None and not _any_part(db):
        build(db)


def _any_part(db: sqlite3.Connection) -> bool:
    return db.execute(
        "SELECT 1 FROM sqlite_master WHERE name IN ('cjk_bg', 'cjk_bg_dirty', "
        "'obs_cjk_ai', 'obs_cjk_au', 'obs_cjk_ad') LIMIT 1"
    ).fetchone() is not None


def drain(db: sqlite3.Connection, limit: int = DRAIN_LIMIT) -> int:
    """記された行を上限つきで索引へ入れ直す。書き込みのトランザクションの中で呼ぶ。"""
    ids = [int(row[0]) for row in db.execute("SELECT id FROM cjk_bg_dirty ORDER BY id LIMIT ?", (limit,))]
    for identifier in ids:
        db.execute("DELETE FROM cjk_bg WHERE rowid = ?", (identifier,))
        row = db.execute("SELECT title, content FROM observations WHERE id = ?", (identifier,)).fetchone()
        if row is not None:
            db.execute(
                "INSERT INTO cjk_bg(rowid, title, content) VALUES (?, ?, ?)",
                (identifier, grams(row[0]), grams(row[1])),
            )
        db.execute("DELETE FROM cjk_bg_dirty WHERE id = ?", (identifier,))
    return len(ids)


def rollback(db: sqlite3.Connection) -> None:
    for statement in ROLLBACK_SQL:
        db.execute(statement)


def term_hits(db: sqlite3.Connection, term: str) -> tuple[set[int], set[int]]:
    """語を題に含む id と、本文に含む id。記された行の扱いは呼び出し側がする。"""
    query = phrase(term)
    title = {int(r[0]) for r in db.execute("SELECT rowid FROM cjk_bg WHERE cjk_bg MATCH ?", (f'title : "{query}"',))}
    content = {int(r[0]) for r in db.execute("SELECT rowid FROM cjk_bg WHERE cjk_bg MATCH ?", (f'content : "{query}"',))}
    return title, content


def main(argv: list[str] | None = None) -> int:
    """既存の DB へ索引を作る・撤去する・状態を見る。DB の場所は ``ERINYS_DB_PATH``(既定 ~/.erinys/memory.db)。"""
    from .config import ErinysConfig
    from .db import get_db

    args = sys.argv[1:] if argv is None else argv
    if len(args) != 1 or args[0] not in {"build", "rollback", "status"}:
        print("usage: python -m erinys_memory.cjk_index build|rollback|status", file=sys.stderr)
        return 2
    db = get_db(ErinysConfig())
    try:
        if args[0] == "build":
            if _any_part(db):
                print("index already present (run rollback first to rebuild)", file=sys.stderr)
                return 1
            count = build(db)
            db.commit()
            print(f"built: {count} rows")
        elif args[0] == "rollback":
            rollback(db)
            db.commit()
            print("removed")
        else:
            dirty = db.execute("SELECT count(*) FROM cjk_bg_dirty").fetchone()[0] if installed(db) else None
            print(f"installed={installed(db)} dirty={dirty}")
    finally:
        db.close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

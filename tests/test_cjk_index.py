"""2 文字組の索引が、全件走査と同じ id を同じ順に返すことを確かめる。語はすべて作り物。"""
from __future__ import annotations

import random
import sqlite3

import pytest
from erinys_memory import cjk_index, search
from erinys_memory.search import rrf_hybrid_search
from test_search_regression import _insert, _make_db


def _both(db: sqlite3.Connection, query: str, project: str | None = None, limit: int = 50) -> tuple[list[int], list[int]]:
    terms = search._cjk_terms(query)
    scan = [row[0] for row in search._scan_cjk_rows(db, terms, project, limit)]
    assert cjk_index.installed(db)
    indexed = search._fetch_cjk_ids(db, query, project, limit)
    return scan, indexed


def _indexed_db() -> sqlite3.Connection:
    db = _make_db()
    cjk_index.build(db)
    db.commit()
    return db


def test_two_char_term_and_title_weight() -> None:
    db = _indexed_db()
    content_only = _insert(db, "メモ", "会議の準備をする")
    title_hit = _insert(db, "準備の段取り", "特になし")
    both = _insert(db, "準備", "準備をする")
    cjk_index.drain(db)
    scan, indexed = _both(db, "準備")
    assert scan == indexed == [both, title_hit, content_only]


def test_terms_with_nakaguro_and_double_hyphen() -> None:
    db = _indexed_db()
    a = _insert(db, "記録", "ジョン・スミスの件")
    b = _insert(db, "記録", "ジョン゠スミスの件")
    _insert(db, "記録", "ジョンとスミスの件")
    cjk_index.drain(db)
    assert _both(db, "ジョン・スミス") == ([a], [a])
    assert _both(db, "ジョン゠スミス") == ([b], [b])


def test_no_false_match_across_runs() -> None:
    db = _indexed_db()
    _insert(db, "記録", "東京abc都庁")
    _insert(db, "記録", "東京 都庁")
    hit = _insert(db, "記録", "東京都庁")
    cjk_index.drain(db)
    assert _both(db, "東京都庁") == ([hit], [hit])


def test_schema_forbids_null_text_and_grams_accepts_none() -> None:
    db = _indexed_db()
    with pytest.raises(sqlite3.IntegrityError):
        db.execute("INSERT INTO observations (title, content, project) VALUES (?, NULL, 'test')", ["題"])
    assert cjk_index.grams(None) == ""
    empty = _insert(db, "準備", "")
    cjk_index.drain(db)
    assert _both(db, "準備") == ([empty], [empty])


def test_update_and_delete_are_seen_before_and_after_drain() -> None:
    db = _indexed_db()
    a = _insert(db, "記録", "予算の相談")
    b = _insert(db, "記録", "予算の確認")
    cjk_index.drain(db)
    db.execute("UPDATE observations SET content = '日程の相談' WHERE id = ?", [a])
    db.execute("DELETE FROM observations WHERE id = ?", [b])
    c = _insert(db, "予算", "新しい行")
    assert db.execute("SELECT count(*) FROM cjk_bg_dirty").fetchone()[0] == 3
    assert _both(db, "予算") == ([c], [c])
    assert _both(db, "日程") == ([a], [a])
    cjk_index.drain(db)
    assert db.execute("SELECT count(*) FROM cjk_bg_dirty").fetchone()[0] == 0
    assert _both(db, "予算") == ([c], [c])
    assert _both(db, "日程") == ([a], [a])


def test_raw_sql_writes_are_marked_dirty() -> None:
    db = _indexed_db()
    cursor = db.execute("INSERT INTO observations (title, content, project) VALUES ('生の書き込み', '索引の外', 'test')")
    assert db.execute("SELECT id FROM cjk_bg_dirty").fetchall()[0][0] == cursor.lastrowid
    assert _both(db, "索引") == ([cursor.lastrowid], [cursor.lastrowid])


def test_falls_back_to_scan_without_index() -> None:
    db = _make_db()
    target = _insert(db, "会議準備", "架空商事の方針")
    assert not cjk_index.installed(db)
    assert search._fetch_cjk_ids(db, "架空商事", None, 50) == [target]


def test_falls_back_when_term_is_unindexable() -> None:
    db = _indexed_db()
    hit = _insert(db, "記録", "卦䷀乾の話")
    cjk_index.drain(db)
    assert not cjk_index.indexable("䷀乾")
    assert search._fetch_cjk_ids(db, "䷀乾", None, 50) == [hit]


def test_filters_by_project_like_fts() -> None:
    db = _indexed_db()
    allowed = _insert(db, "架空商事の準備", "営業方針", project="allowed")
    _insert(db, "架空商事の準備", "他", project="other")
    cjk_index.drain(db)
    assert _both(db, "架空商事", project="allowed") == ([allowed], [allowed])
    rows = rrf_hybrid_search(db, "架空商事", [], project="allowed", limit=3)
    assert [row["id"] for row in rows] == [allowed]


def test_hybrid_search_finds_japanese_word_inside_sentence() -> None:
    for build in (False, True):
        db = _make_db()
        if build:
            cjk_index.build(db)
        target = _insert(db, "週次の記録", "来週の会議準備は架空商事の件を先に片づける")
        _insert(db, "別の記録", "天気の話だけ")
        rows = rrf_hybrid_search(db, "架空商事", [], limit=3)
        assert [row["id"] for row in rows] == [target], build


def test_merge_keeps_fts_rows_untouched_without_cjk_terms() -> None:
    fts_rows = [(7, 1), (3, 2)]
    assert search._merge_lexical([], fts_rows) == fts_rows
    assert search._merge_lexical([3, 9], fts_rows) == [(3, 1), (9, 2), (7, 3)]


def test_random_corpus_matches_scan_with_and_without_dirty_rows() -> None:
    rng = random.Random(27)
    alphabet = "準備予算会議日程記録確認相談東京都庁カタログ・ー゠"
    db = _indexed_db()

    def text() -> str:
        return "".join(rng.choice(alphabet + "  ab") for _ in range(rng.randint(0, 30)))

    for _ in range(300):
        _insert(db, text(), text())
    cjk_index.drain(db, limit=10_000)
    for identifier in rng.sample(range(1, 301), 40):
        db.execute("UPDATE observations SET content = ? WHERE id = ?", [text(), identifier])
    for identifier in rng.sample(range(1, 301), 20):
        db.execute("DELETE FROM observations WHERE id = ?", [identifier])
    for _ in range(30):
        _insert(db, text(), text())
    queries = ["".join(rng.choice(alphabet) for _ in range(rng.randint(2, 4))) for _ in range(200)]
    queries += ["準備と予算の会議", "東京都庁のカタログ", "記録・確認ー相談"]
    for stage in ("dirty", "drained"):
        if stage == "drained":
            cjk_index.drain(db, limit=10_000)
        for query in queries:
            for limit in (1, 5):
                scan, indexed = _both(db, query, limit=limit)
                assert scan == indexed, (stage, query, limit)


def test_ensure_builds_only_on_empty_db_and_rollback_removes_all() -> None:
    db = _make_db()
    cjk_index.ensure(db)
    assert cjk_index.installed(db)
    cjk_index.rollback(db)
    assert not cjk_index.installed(db)
    _insert(db, "準備", "既存の行")
    cjk_index.ensure(db)
    assert not cjk_index.installed(db)
    names = {row[0] for row in db.execute("SELECT name FROM sqlite_master WHERE name LIKE '%cjk%'")}
    assert names == set()


def test_module_entry_builds_status_and_rolls_back(tmp_path, monkeypatch, capsys) -> None:
    path = tmp_path / "m.db"
    db = _make_db()
    _insert(db, "準備", "既存の行")
    disk = sqlite3.connect(path)
    db.backup(disk)
    disk.close()
    from erinys_memory import config

    real = config.ErinysConfig
    monkeypatch.setattr(config, "ErinysConfig", lambda: real(db_path=str(path)))
    assert cjk_index.main(["build"]) == 0
    assert cjk_index.main(["build"]) == 1
    assert cjk_index.main(["status"]) == 0
    assert "installed=True dirty=0" in capsys.readouterr().out
    check = sqlite3.connect(path)
    assert search._fetch_cjk_ids(check, "準備", None, 5) == [1]
    check.close()
    assert cjk_index.main(["rollback"]) == 0
    check = sqlite3.connect(path)
    assert not cjk_index.installed(check)
    check.close()
    assert cjk_index.main(["nope"]) == 2

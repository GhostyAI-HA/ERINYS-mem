"""架空の会話のみで出所と訂正の範囲を検査する。"""
import json
import sqlite3

from erinys_memory.conversation import user_text, extract_turn
from erinys_memory.preference_extract import extract_preferences
from erinys_memory.receipt_resolution import resolve_receipts, separate_sources


def test_codex_roles():
    payload = {"type": "message", "role": "user", "content": [
        {"type": "input_text", "text": "毎回、履歴を確認すること"},
        {"type": "output_text", "text": "案を採用"},
        {"type": "input_text", "text": "<hook_prompt>システム通知"},
    ]}
    record = {"type": "response_item", "payload": payload}
    assert user_text(record) == "毎回、履歴を確認すること"
    assert extract_preferences(user_text(record))
    for role in ("assistant", "developer", "system"):
        assert not user_text({**record, "payload": {**payload, "role": role}})
    assert not user_text({"type": "event_msg", "payload": payload})


def test_one_off_and_quotes():
    for text in ("今回だけ必ず保存して", "毎回確認すること？", "AI：「毎回確認すること」",
                 "Assistant: I prefer green apples.", "The AI suggested I prefer green apples.", "Do I prefer green apples?",
                 "Another Claude session sent a message: 毎回確認すること"):
        assert not extract_preferences(text)


def receipt(user, decision="Not observed", session="a"):
    return {"content": f"Context:\n- {user}\n\nOptions:\n- 案\n\nDecision:\n- {decision}\n\nWhy:\n- 理由",
            "metadata": json.dumps({"schema": "ha-memory-receipt-v1", "session_id": session})}


def test_legacy_mix():
    row = receipt("案は？", "必ず案を採用すること")
    row["title"] = "Preference and constraint receipt"
    view = separate_sources(row)
    assert "Preference" not in view["title"]
    assert "承認未確認" in view["content"]
    assert "Decision:" in row["content"]
    system = {**row, **receipt("<system-reminder>毎回確認すること", "必ず保存する")}
    assert "Preference" not in separate_sources(system)["title"]
    assert "本人発言なし" in separate_sources(system)["content"]


def resolve(query, first, *later):
    db = sqlite3.connect(":memory:")
    db.row_factory = sqlite3.Row
    db.execute("create table observations(id integer primary key, content, metadata, created_at)")
    for index, row in enumerate((first, *later)):
        db.execute("insert into observations values(?,?,?,?)",
                   (index, row["content"], row["metadata"], f"2026-02-01 00:0{index}:00"))
    old = dict(db.execute("select * from observations where id=0").fetchone())
    return resolve_receipts(db, [old], query, ["o.id < ?"], [3])


def test_name_and_scope():
    old = receipt("どちら？", "Paris Design")
    assert resolve("Paris Design", old, receipt("Paris はArtの方"))[0]["id"] == 1
    for item in (receipt("Paris はArtの方？"), receipt("Paris はArtの方", session="b"),
                 receipt("どうする？", "Paris はArtの方"), receipt("今回だけParis はArtの方")):
        assert not resolve("Paris Design", old, item)
    assert not resolve("Paris Design", old, receipt("a"), receipt("b"), receipt("Paris はArtの方"))


def test_length_feedback():
    old = receipt("Orionの説明をもっと長くして")
    draft = receipt("Orionの投稿を作って")
    short = receipt("長すぎる")
    assert resolve("Orionの長さ", old, draft, short)
    assert not resolve("Orionの長さ", old, receipt("別の投稿を作って"), short)
    assert not resolve("Orionの予算", old, draft, short)


def test_scope_and_timezone():
    def turn(text):
        return extract_turn({"type": "user", "message": {"content": text}})

    for text in ("今回だけ英語で返信して", "この返信だけ日本語で"):
        assert turn(text)["temporary_reply"]
        assert not turn(text)["preferences"]
    assert turn("タイムゾーンはAsia/Tokyoです。")["preferences"] == ["本人のタイムゾーン候補: Asia/Tokyo"]
    for text in ("今日だけタイムゾーンはEurope/London", "タイムゾーンはMars/Base",
                 "AIの提案は今後毎回保存すること", "AIが今後必ず確認することを提案した"):
        assert not turn(text)["preferences"]

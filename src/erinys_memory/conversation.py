"""ログを読み取るだけで保存や外部送信はしない。"""
from __future__ import annotations

import re
from typing import Any

from .preference_extract import human_input, temporary_reply, extract_preferences

_PASTED = re.compile(r"<pasted_content\b[^>]*>.*?</pasted_content>", re.DOTALL)


def user_text(record: dict[str, Any]) -> str:
    """会話ログ1行から、ユーザー本人が打った文字だけを返す。他は空文字。

    自動実行 (entrypoint=sdk-*) の指示文と、貼り付けた資料 (<pasted_content>) は本人の言葉でないので除く。
    """
    if record.get("isMeta") or record.get("isSidechain") or str(record.get("entrypoint") or "").startswith("sdk"):
        return ""
    if record.get("type") == "response_item":
        payload = record.get("payload")
        if (not isinstance(payload, dict) or payload.get("type") != "message"
                or payload.get("role") != "user"):
            return ""
        blocks = payload.get("content")
        if not isinstance(blocks, list):
            return ""
        return human_input("\n".join(b["text"] for b in blocks if isinstance(b, dict)
                          and b.get("type") == "input_text" and isinstance(b.get("text"), str)))
    if record.get("type") != "user":
        return ""
    text = _PASTED.sub(" ", _message_text(record)).strip()
    if not text or text.startswith(("<", "[Request interrupted", "Caveat:")):
        return ""
    return human_input(text)


def _message_text(record: dict[str, Any]) -> str:
    message = record.get("message") or {}
    if not isinstance(message, dict) or message.get("role", "user") != "user":
        return ""
    content = message.get("content")
    if isinstance(content, list):
        parts = [part.get("text", "") for part in content
                 if isinstance(part, dict) and part.get("type") == "text" and isinstance(part.get("text"), str)]
        content = "\n".join(parts)
    return content if isinstance(content, str) else ""


def extract_turn(record: dict[str, Any]) -> dict[str, object]:
    """本人の発言だけから継続候補と一時的な返信指示を分ける。"""
    text = user_text(record)
    return {"user_text": text, "preferences": extract_preferences(text),
            "temporary_reply": temporary_reply(text)}

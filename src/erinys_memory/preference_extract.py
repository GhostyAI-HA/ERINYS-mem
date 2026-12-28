"""Preference and implicit-connection extraction from conversation text.

Extracts user preferences, habits, opinions, and implicit interests
from raw conversation text using regex patterns, producing synthetic
text fragments for index augmentation.
"""

from __future__ import annotations

import re
from typing import Sequence
from zoneinfo import ZoneInfo, ZoneInfoNotFoundError


PREFERENCE_PATTERNS: list[tuple[re.Pattern[str], str]] = [
    (re.compile(r"\bI (?:usually |always |generally )?prefer (.{5,80}?)(?:\.|,|$)", re.I),
     "User preference: {}"),
    (re.compile(r"\bI (?:really )?(?:like|love|enjoy) (.{5,80}?)(?:\.|,|$)", re.I),
     "User enjoys: {}"),
    (re.compile(r"\bI (?:don'?t|do not|never) (?:like|want|care for) (.{5,80}?)(?:\.|,|$)", re.I),
     "User dislikes: {}"),
    (re.compile(r"\bmy favorite (?:\w+ )?(?:is|are) (.{5,80}?)(?:\.|,|$)", re.I),
     "User favorite: {}"),
    (re.compile(r"\bI always (.{5,80}?)(?:\.|,|$)", re.I),
     "User habit: always {}"),
    (re.compile(r"\bI tend to (.{5,80}?)(?:\.|,|$)", re.I),
     "User tendency: {}"),
    (re.compile(r"\bI (?:typically|normally|regularly) (.{5,80}?)(?:\.|,|$)", re.I),
     "User habit: {}"),
    (re.compile(r"\bI (?:use|rely on|work with) (.{5,60}?)(?:\.|,|$)", re.I),
     "User uses: {}"),
    (re.compile(r"\bI (?:recommend|suggest) (.{5,80}?)(?:\.|,|$)", re.I),
     "User recommends: {}"),
    (re.compile(r"\bI (?:think|believe|feel) (?:that )?(.{5,80}?)(?:\.|,|$)", re.I),
     "User opinion: {}"),
    (re.compile(r"\b(?:In my (?:opinion|experience|view)),? (.{5,80}?)(?:\.|,|$)", re.I),
     "User opinion: {}"),
    (re.compile(r"\bI (?:still )?remember (.{5,80}?)(?:\.|,|$)", re.I),
     "User memory: {}"),
    (re.compile(r"\bI used to (.{5,80}?)(?:\.|,|$)", re.I),
     "User past habit: {}"),
    (re.compile(r"\b(?:when I was|growing up|back in) (.{5,80}?)(?:\.|,|$)", re.I),
     "User background: {}"),
    (re.compile(r"\bI (?:studied|majored in|graduated from) (.{5,80}?)(?:\.|,|$)", re.I),
     "User education: {}"),
    (re.compile(r"\bI (?:work|worked) (?:at|for|in|as) (.{5,80}?)(?:\.|,|$)", re.I),
     "User career: {}"),
    (re.compile(r"\bI(?:'m| am) (?:a |an )?(.{5,60}?)(?:\.|,|$)", re.I),
     "User identity: {}"),
    (re.compile(r"\bI (?:can'?t stand|hate|detest|loathe) (.{5,60}?)(?:\.|,|$)", re.I),
     "User strongly dislikes: {}"),
    (re.compile(r"\bI(?:'ve| have) (?:always |never )?(?:been|wanted) (.{5,80}?)(?:\.|,|$)", re.I),
     "User aspiration: {}"),
]

IMPLICIT_PATTERNS: list[tuple[re.Pattern[str], str]] = [
    (re.compile(r"\bI(?:'m| am) (?:interested|curious) (?:in|about) (.{5,80}?)(?:\.|,|$)", re.I),
     "User interest: {}"),
    (re.compile(r"\bI(?:'ve| have) been (?:thinking|wondering|looking into) (.{5,60}?)(?:\.|,|$)", re.I),
     "User exploring: {}"),
    (re.compile(r"\bI (?:need|want) (?:to |a |some )?(.{5,80}?)(?:\.|,|$)", re.I),
     "User need: {}"),
    (re.compile(r"\bI(?:'m| am) (?:looking|searching|trying) (?:for|to) (.{5,80}?)(?:\.|,|$)", re.I),
     "User seeking: {}"),
    (re.compile(r"\bI(?:'m| am) (?:struggling|having trouble) with (.{5,60}?)(?:\.|,|$)", re.I),
     "User challenge: {}"),
    (re.compile(r"\bI(?:'m| am) (?:good|experienced|skilled) (?:at|in|with) (.{5,60}?)(?:\.|,|$)", re.I),
     "User skill: {}"),
    (re.compile(r"\bI (?:know how to|can) (.{5,60}?)(?:\.|,|$)", re.I),
     "User capability: {}"),
    (re.compile(r"\bI(?:'m| am) (?:planning|hoping|considering) (?:to |on )?(.{5,80}?)(?:\.|,|$)", re.I),
     "User plan: {}"),
    (re.compile(r"\bI (?:recently|just) (?:started|began|joined|signed up for) (.{5,60}?)(?:\.|,|$)", re.I),
     "User recent activity: {}"),
]


def _apply_patterns(
    text: str,
    patterns: Sequence[tuple[re.Pattern[str], str]],
) -> list[str]:
    """Apply regex patterns to text and return formatted synthetic fragments."""
    results: list[str] = []
    seen: set[str] = set()
    for pattern, template in patterns:
        for m in pattern.finditer(text):
            captured = m.group(1).strip().rstrip(".,;:!?")
            if len(captured) < 4:
                continue
            key = captured.lower()
            if key in seen:
                continue
            seen.add(key)
            results.append(template.format(captured))
    return results


_TEMPORARY = re.compile(
    r"この返信だけ|今日だけ|一時的に|今回(?:の[^。！？\n]{1,24}?)?(?:だけ|限り|に限り)|一度だけ|この(?:回|件)だけ|"
    r"\b(?:just this once|for (?:this|the current) [\w -]{1,24} only|this time only|"
    r"today only|for now|for this one|temporarily)\b", re.I,
)
_REVISION = re.compile(
    r"訂正(?:です|します|[。:：])|今後.{0,60}(?:変更し|切り替え)|"
    r"\b(?:switched permanently|permanent change|correction:)\b", re.I,
)
_REPORTED = re.compile(
    r'[「『“”」』"`<>]|(?:^|\s)[‘\x27]|(?:同僚|他人|彼女|彼)(?:は|が)|'
    r"\b(?:wrote|said|quoted|not my preference)\b", re.I,
)
_ATTRIBUTION = re.compile(
    r"引用(?:します|する|文|元|[：:])|(?:同僚|他人|彼女|彼)の(?:発言|言葉|意見)|"
    r"\b(?:wrote|said|quoted|not my preference)\b", re.I,
)
_QUOTED_SPAN = re.compile(
    r'「[^」]*」|『[^』]*』|“[^”]*”|‘[^’]*’|"[^"]*"|\x60[^\x60]*\x60'
)
_SENSITIVE = re.compile(
    r"許可|承認|認証|パスワード|秘密鍵|トークン|\b(?:permission|authorize|password|secret|token|api.key)\b", re.I,
)


_HOME_ZONE = re.compile(
    r"(?:(?i:my (?:permanent )?(?:home )?time ?zone is (?:now )?)|"
    r"(?:私の)?(?:普段の|通常の|自宅の)?タイムゾーンは\s*)"
    r"(?P<zone>[A-Za-z]+(?:/[A-Za-z0-9_+-]+){1,2}|UTC)(?:です)?[。.]?"
)


def _home_zone(statement: str) -> str | None:
    match = _HOME_ZONE.fullmatch(statement)
    if not match:
        return None
    try:
        ZoneInfo(match["zone"])
    except ZoneInfoNotFoundError:
        return None
    return match["zone"]


def temporary_reply(text: str) -> bool:
    """今回限りの応答言語。引用や資料の対象言語は含めない。"""
    if _REPORTED.search(text) or _ATTRIBUTION.search(text):
        return False
    return bool(re.search(
        r"(?:今回(?:の(?:回答|返信|返答))?(?:だけ|に限り)|この返信だけ)[、,\s]*"
        r"(?:(?:回答|返信|返答)は)?(?:[ァ-ヶー一-龥]{1,10}語|英文|和文)"
        r"(?:で(?:返信|回答|返答|お願い)|にして|で?\s*(?:[。！!]|$))", text))


def memory_scope_signals(text: str) -> set[str]:
    """受付の注意表示用。発言本文や権限を後続ターンへ渡さない。"""
    # 引用の内容は判定しない。見出しの指定など、外側の指示だけを読む。
    outside = _QUOTED_SPAN.sub(" ", text)
    if _REPORTED.search(outside) or _ATTRIBUTION.search(outside):
        return set()
    signals = {name for name, pattern in (("temporary", _TEMPORARY), ("revision", _REVISION))
               if pattern.search(outside)}
    if extract_preferences(text):
        signals.add("preference")
    return signals


_AI_REPORT = re.compile(r"(?:(?:the )?(?:AI|assistant|ChatGPT|Claude|Codex) (?:suggests?|suggested|proposes?|proposed|recommends?|recommended)\b)|(?:AI|アシスタント|ChatGPT|Codex|Claude|モデル)(?:が|は|の(?:提案|案|回答|方針|意見))", re.I)


def _personal_statements(text: str) -> list[str]:
    """出所が曖昧な引用・コードは入力全体を候補外にする。"""
    if _AI_REPORT.search(text) or _REPORTED.search(text) or _ATTRIBUTION.search(text) or _SENSITIVE.search(text):
        return []
    return [s.strip() for s in re.split(r"(?<=[。！？])|(?<=[.!?])\s+", text)
            if s.strip() and not _TEMPORARY.search(s)]


def human_input(text: str) -> str:
    """メッセージに併記されたホストの通知は本人の発言に含めない。"""
    text = re.split(r"<(?:hook_prompt|system-reminder|environment_context|pasted_content|agent-message)\b", text)[0].strip()
    if text.startswith(("<", "# AGENTS.md", "Another Claude session sent a message:", "[Request interrupted", "Caveat:")):
        return ""
    return text


def direct_statement(text: str) -> bool:
    return bool(text and not (_REPORTED.search(text) or _ATTRIBUTION.search(text)
                              or re.search(r"[?？]|(?:かな|ですか|だっけ)[。！!]*$|^(?:AI|Assistant|回答|提案)[:：]", text, re.I)))


def standing_instruction(text: str) -> bool:
    """継続指示または明示的な保存依頼だけを対象にする。"""
    if _AI_REPORT.search(text) or not direct_statement(text) or _TEMPORARY.search(text) or _SENSITIVE.search(text):
        return False
    if re.search(r"今回|今日だけ|一旦|とりあえず|この件|この投稿", text):
        return False
    return bool(re.search(
        r"(?:今後|これからは|毎回|いつも|必ず).{1,100}(?:して|する|しない|確認|保存|使う|お願い|忘れず)|"
        r"(?:確認する|見る|保存する|使用する|使う|しない)こと[。！!]*$", text))


def extract_preferences(text: str) -> list[str]:
    """Extract preference/habit/opinion expressions from text.

    Returns a list of synthetic text fragments like:
      "User preference: PostgreSQL over MySQL"
      "User enjoys: hiking on weekends"
    """
    items = []
    text = human_input(text)
    if standing_instruction(text) and len(text) <= 150:
        items.append(f"本人の継続指示候補: {text}")
    for statement in _personal_statements(text):
        if not direct_statement(statement):
            continue
        if zone := _home_zone(statement):
            items.append(f"本人のタイムゾーン候補: {zone}")
            continue
        items.extend(_apply_patterns(statement, PREFERENCE_PATTERNS))
        if (re.match(r"^(?:私は)?(?:どの案件でも)?普段[はの、]", statement)
                and re.search(r"(?:が好きです|が好みです|を使っています)。?$", statement)
                and len(statement) <= 100):
            items.append(f"本人の普段の選択候補: {statement}")
    return list(dict.fromkeys(items))


def extract_implicit_connections(text: str) -> list[str]:
    """Extract implicit interest/need/skill expressions from text.

    Returns a list of synthetic text fragments like:
      "User interest: machine learning"
      "User seeking: a new job in data science"
    """
    return list(dict.fromkeys(item for s in _personal_statements(text)
                              for item in _apply_patterns(s, IMPLICIT_PATTERNS)))


def extract_all(text: str) -> list[str]:
    """Extract both preferences and implicit connections."""
    text = human_input(text)
    return extract_preferences(text) + extract_implicit_connections(text)

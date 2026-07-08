#!/usr/bin/env python3
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List


ROOT = Path(__file__).resolve().parent
DEFAULT_DSL_PATH = ROOT / "answer.dsl"


def _split_tokens(value: str) -> List[str]:
    return [item.strip() for item in value.split("|") if item.strip()]


def _parse_intent_patterns(value: str) -> List[List[str]]:
    patterns: List[List[str]] = []
    for branch in value.split("|"):
        branch = branch.strip()
        if not branch:
            continue
        normalized = branch.replace("&", "+")
        required = [token.strip() for token in normalized.split("+") if token.strip()]
        if required:
            patterns.append(required)
    return patterns


@dataclass
class AnswerDSL:
    replies: Dict[str, str]
    keywords: Dict[str, List[str]]
    intents: Dict[str, List[List[str]]]

    def reply(self, key: str, default: str = "") -> str:
        return self.replies.get(key, default)

    def keyword_list(self, key: str) -> List[str]:
        return self.keywords.get(key, [])

    def matches_keyword(self, key: str, text: str) -> bool:
        return any(keyword in text for keyword in self.keyword_list(key))

    def remove_keywords(self, key: str, text: str) -> str:
        cleaned = text
        for keyword in self.keyword_list(key):
            cleaned = cleaned.replace(keyword, "")
        return cleaned

    def matches_intent(self, key: str, text: str) -> bool:
        for required_tokens in self.intents.get(key, []):
            if all(token in text for token in required_tokens):
                return True
        return False

    def iter_reply_items(self):
        return self.replies.items()


def load_answer_dsl(path: Path | None = None) -> AnswerDSL:
    dsl_path = Path(path or DEFAULT_DSL_PATH)
    replies: Dict[str, str] = {}
    keywords: Dict[str, List[str]] = {}
    intents: Dict[str, List[List[str]]] = {}

    section = None
    for raw_line in dsl_path.read_text(encoding="utf-8").splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#"):
            continue
        if line.startswith("[") and line.endswith("]"):
            section = line[1:-1].strip().lower()
            continue
        if "=" not in line or section is None:
            continue

        key, value = [part.strip() for part in line.split("=", 1)]
        if section == "replies":
            replies[key] = value
        elif section == "keywords":
            keywords[key] = _split_tokens(value)
        elif section == "intents":
            intents[key] = _parse_intent_patterns(value)

    return AnswerDSL(replies=replies, keywords=keywords, intents=intents)

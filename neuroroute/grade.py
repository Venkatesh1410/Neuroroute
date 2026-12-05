"""Graders for the rehearsal. Exact or numeric where the question allows it."""

from __future__ import annotations

import re

_ABSTAIN = (
    "don't have",
    "do not have",
    "not in the documents",
    "does not contain",
    "does not provide",
    "does not specify",
    "do not contain",
    "not possible to compare",
    "cannot answer",
    "can't answer",
    "cannot say",
    "can't say",
    "not enough",
    "insufficient",
    "unable to",
    "i don't know",
    "i do not know",
)


def is_abstain(text: str | None) -> bool:
    if not text:
        return False
    low = text.lower()
    return any(phrase in low for phrase in _ABSTAIN)


def numbers_in(text: str) -> list[float]:
    return [float(n) for n in re.findall(r"\d+(?:\.\d+)?", text or "")]


def numbers_match(text: str, gold: list[float], tol: float = 1e-6) -> bool:
    found = numbers_in(text or "")
    if not gold:
        return True
    for target in gold:
        if not any(abs(value - target) <= tol for value in found):
            return False
    return True


def grade(item: dict, text: str | None, abstained: bool) -> bool:
    if item["unanswerable"]:
        return abstained or is_abstain(text)
    if abstained or is_abstain(text):
        return False
    body = text or ""
    if item.get("gold_numbers") and not numbers_match(body, item["gold_numbers"]):
        return False
    for fragment in item.get("gold_fragments") or []:
        if fragment.lower() not in body.lower():
            return False
    return True

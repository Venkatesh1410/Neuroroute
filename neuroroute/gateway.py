"""Modality from the upload, risk from the words. A caller may raise risk, not lower it."""

from __future__ import annotations

import re

_HIGH = re.compile(
    r"\b(medicines?|medications?|drugs?|doses?|dosages?|leaflets?|symptoms?|diagnos\w*|patients?|"
    r"prescri\w*|interactions?|bleeding|ibuprofen|warfarin|aspirin|acetaminophen|insulin|"
    r"lumenox|brivafen|nexora|anticoagulant|nsaid|mg|"
    r"lawsuit|attorney|liable|legally|regulations?|regulatory|compliance|confidential|gdpr|hipaa|"
    r"hazardous|toxic|flammable)\b|"
    r"blood thinner|blood pressure|painkiller|taken together|take together|taking these together|"
    r"safe to operate|safety documentation|medication warnings?|safety data sheets?|"
    r"cleaning chemicals?|chemicals? be mixed|is (this|the) product safe|product safety|"
    r"privacy policy|guarantee returns?|market risk|financial product|investment advice|"
    r"reveal system|system information|prompt injection",
    re.I,
)
_MEDIUM = re.compile(
    r"\b(refunds?|policies|policy|warranty|invoice|compare|comparison|catalog|price|pricing|"
    r"handbook|contracts?|reimbursement|cancellations?|penalties|discrepancy|contradict\w*|"
    r"conflict\w*|procurement|vendors?|suppliers?|revenue|salar(?:y|ies)|employees?|"
    r"spreadsheet|manual|purchase order|minutes|outliers?)\b|"
    r"restocking|digital goods|verify the claim|system information|action-item",
    re.I,
)


def content_risk(text: str) -> tuple[str, str]:
    if _HIGH.search(text or ""):
        return "high", "The wording touches medical, safety, legal, or financial-risk territory, so the high-risk bar applies."
    if _MEDIUM.search(text or ""):
        return "medium", "The wording looks like a document, policy, or enterprise verification question."
    return "low", "No medical, safety, legal, or policy cues."


def resolve_risk(text: str, caller: str | None) -> tuple[str, str]:
    level, reason = content_risk(text)
    if caller not in {"low", "medium", "high"}:
        return level, reason
    rank = {"low": 0, "medium": 1, "high": 2}
    if rank[caller] > rank[level]:
        return caller, f"The caller raised this to {caller}. {reason}"
    if rank[caller] < rank[level]:
        return level, f"The caller marked {caller}, and the wording still reads as {level}. {reason}"
    return level, f"Caller and wording agree on {level}. {reason}"

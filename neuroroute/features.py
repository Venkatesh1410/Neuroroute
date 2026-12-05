"""Query features for the path estimator, and signal features for the fuse."""

from __future__ import annotations

import math
import re

_DOC_CUES = re.compile(
    r"\b(refunds?|policies|policy|restocking|leaflets?|documents?|reports?|handbooks?|contracts?|"
    r"spreadsheets?|minutes|manuals?|vendors?|suppliers?|companies|company|hotels?|plans?|projects?|"
    r"procurement|reimbursement|cancellations?|penalties|employees?|salaries|salary|revenue|warranty|"
    r"northwind|harbor|keel|lumenox|brivafen|zephyr|nexora|catalog|price|pricing|plank|hinge|dowel|linen)\b|"
    r"digital goods|purchase order",
    re.I,
)
_GENERAL_FACT = re.compile(
    r"\b(capital|who invented|who discovered|chemical formula|largest planet|highest population|"
    r"solar system|what is the difference between|difference between)\b|"
    r"^(what is|who is|who was|which country|which planet|where is)\b",
    re.I,
)


def query_features(text: str, risk: str, modality: str) -> list[float]:
    words = re.findall(r"[A-Za-z0-9']+", text or "")
    low = (text or "").lower()
    has_doc = bool(_DOC_CUES.search(low))
    has_digits = bool(re.search(r"\d", text or ""))
    general_fact = bool(
        "capital" in low
        or (
            risk == "low"
            and modality == "text"
            and not has_doc
            and not has_digits
            and len(words) <= 18
            and _GENERAL_FACT.search(low)
        )
    )
    doc_compare = bool(
        any(w in low for w in ("compare", "versus", "window"))
        or ("difference" in low and has_doc)
    )
    hand = [
        math.log1p(len(text or "")),
        math.log1p(len(words)),
        float(len(re.findall(r"\d", text or ""))),
        float(bool(re.search(r"\d\s*[-+*/]\s*\d", text or ""))),
        float(general_fact),
        float(low.strip().startswith("who wrote") or "who wrote" in low),
        float(doc_compare),
        float(any(w in low for w in ("refund", "restocking", "digital goods", "policy"))),
        float(any(w in low for w in ("boxes of", "returned", "each day", "bought", "remain"))),
        float("days after" in low),
        float(any(w in low for w in ("price", "plank", "hinge", "catalog", "dowel"))),
        float(any(w in low for w in ("together", "leaflet", "medicine", "drug", "thinner", "painkiller"))),
        float("total" in low),
        float(risk == "high"),
        float(risk == "medium"),
        float(modality == "image"),
        float(modality == "audio"),
        float(modality == "text"),
    ]
    # Hand features only. Token hashes memorized country names and missed
    # capitals the training cut had never seen.
    return hand


def signal_features(sig: dict) -> list[float]:
    agreement = float(sig.get("agreement") or 0.0)
    logprob = float(sig.get("logprob") or 0.0)
    prior = float(sig.get("estimator_p") or 0.0)
    return [
        logprob,
        agreement,
        prior,
        agreement * prior,
        logprob * (1.0 - prior),
        float(sig.get("relevance") or 0.0),
        float(sig.get("retrieved") or 0.0),
        float(sig.get("tool_accepted") or 0.0),
        float(sig.get("tool_conflict") or 0.0),
        float(0 if sig.get("verifier") is None else sig["verifier"]),
        float(sig.get("verifier_ran") or 0.0),
        float(sig.get("digit_count") or 0.0),
        float(sig.get("tier") == "small"),
        float(sig.get("tier") == "medium"),
        float(sig.get("tier") == "large"),
        float(sig.get("risk") == "high"),
        float(sig.get("risk") == "medium"),
        float(sig.get("abstain_phrase") or 0.0),
        math.log1p(float(sig.get("answer_len") or 0.0)),
    ]


def scale(vec: list[float], mu: list[float], sd: list[float]) -> list[float]:
    return [(v - m) / (s if s else 1.0) for v, m, s in zip(vec, mu, sd)]


def sigmoid(z: float) -> float:
    if z >= 0:
        e = math.exp(-z)
        return 1.0 / (1.0 + e)
    e = math.exp(z)
    return e / (1.0 + e)


def dot_predict(vec: list[float], coef: list[float], intercept: float) -> float:
    z = intercept + sum(a * b for a, b in zip(vec, coef))
    return sigmoid(z)

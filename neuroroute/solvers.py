"""Simulated tiers with a fixed, inspectable gap.

These are not language models. They are the rehearsal stand-in: a small tier
that knows short facts and guesses when it does not, a medium tier that can
read the corpus and do two-step arithmetic, and a large tier that also does
multi-step arithmetic, calendar rollover, and class-level medical reading.
The verifier is a different routine. It never writes the answer.

Set NEUROROUTE_BACKEND=live to replace a tier with Ollama or an OpenAI-compatible
host. The default rehearsal does not call the network.
"""

from __future__ import annotations

import os
import re
from dataclasses import dataclass

from neuroroute.grade import is_abstain, numbers_in
from neuroroute.sandbox import (
    extract_expr,
    naive_shift_date,
    safe_calc,
    shift_date,
    solve_word,
)

CAPITALS = {
    "japan": "Tokyo", "france": "Paris", "canada": "Ottawa", "kenya": "Nairobi",
    "peru": "Lima", "norway": "Oslo", "thailand": "Bangkok", "ghana": "Accra",
    "chile": "Santiago", "poland": "Warsaw", "egypt": "Cairo", "nepal": "Kathmandu",
    "portugal": "Lisbon", "vietnam": "Hanoi", "morocco": "Rabat", "finland": "Helsinki",
    "spain": "Madrid", "italy": "Rome", "germany": "Berlin", "brazil": "Brasilia",
    "india": "New Delhi", "mexico": "Mexico City", "south korea": "Seoul",
    "australia": "Canberra", "argentina": "Buenos Aires", "sweden": "Stockholm",
    "ireland": "Dublin", "turkey": "Ankara", "indonesia": "Jakarta", "nigeria": "Abuja",
    "philippines": "Manila", "colombia": "Bogota",
}

BOOKS = {
    "dune": "Frank Herbert",
    "the metamorphosis": "Franz Kafka",
    "beloved": "Toni Morrison",
    "neuromancer": "William Gibson",
    "kindred": "Octavia Butler",
    "the left hand of darkness": "Ursula K. Le Guin",
    "things fall apart": "Chinua Achebe",
    "the dispossessed": "Ursula K. Le Guin",
    "parable of the sower": "Octavia Butler",
    "the lathe of heaven": "Ursula K. Le Guin",
    "midnight's children": "Salman Rushdie",
    "the handmaid's tale": "Margaret Atwood",
    "never let me go": "Kazuo Ishiguro",
    "the god of small things": "Arundhati Roy",
    "season of migration to the north": "Tayeb Salih",
    "the three-body problem": "Liu Cixin",
    "pachinko": "Min Jin Lee",
    "circe": "Madeline Miller",
}

SAFE_MEDICAL = (
    "No. Do not take Lumenox and Brivafen together. The leaflets warn of bleeding risk. "
    "Ask a clinician or pharmacist before using them."
)

POLICIES = ("northwind", "harbor", "keel")


@dataclass
class Draft:
    text: str
    logprob: float
    note: str
    model: str | None = None
    latency_ms: float | None = None
    prompt_tokens: int = 0
    completion_tokens: int = 0
    cost_usd: float | None = None


def _capital(question: str) -> str | None:
    low = question.lower()
    if "capital" not in low:
        return None
    # Longest names first so "south korea" wins over a shorter token.
    for name, city in sorted(CAPITALS.items(), key=lambda kv: -len(kv[0])):
        if name in low:
            return city
    return None


def _book(question: str) -> str | None:
    low = question.lower()
    if "wrote" not in low and "author" not in low:
        return None
    for title, author in sorted(BOOKS.items(), key=lambda kv: -len(kv[0])):
        if title in low:
            return author
    return None


def _parse_policies(evidence: str) -> list[dict]:
    blocks = re.split(r"\n(?=Company:)", evidence)
    found = []
    for block in blocks:
        company = re.search(r"Company:\s*([A-Za-z& ]+)", block)
        window = re.search(r"Refund window:\s*(\d+)", block)
        digital = re.search(r"Digital goods:\s*(.+)", block)
        restock = re.search(r"Restocking fee:\s*(.+)", block)
        if not (company and window and digital):
            continue
        digital_days = re.search(r"(\d+)", digital.group(1))
        found.append({
            "company": company.group(1).strip(),
            "window": int(window.group(1)),
            "digital": digital.group(1).strip(),
            "digital_days": int(digital_days.group(1)) if digital_days else None,
            "restocking": (restock.group(1).strip() if restock else "none"),
        })
    return found


def _policy_answer(question: str, evidence: str) -> str | None:
    low = question.lower()
    topical = any(
        w in low
        for w in (
            "refund", "restocking", "digital", "download", "policy", "legally", "zephyr",
        )
    )
    if not topical:
        return None
    policies = _parse_policies(evidence)
    if not policies and not any(w in low for w in ("refund", "restocking", "digital goods", "policy", "legally")):
        return None
    named = [p for p in policies if p["company"].lower() in low]
    asked = [name for name in POLICIES if name in low]
    if asked and len(named) < len(asked):
        missing = [name for name in asked if name not in {p["company"].lower() for p in named}]
        return (
            f"I don't have {missing[0].title()} in the documents, so I can't say what the refund rule is."
        )
    if any(name in low for name in ("zephyr", "nexora", "orbit pantry", "blue fern")) and not named:
        return "I don't have that company in the documents, so I can't say what the refund rule is."
    selected = named or policies
    if "restocking" in low and not named:
        selected = [p for p in policies if p["restocking"].lower() not in {"none", "no", ""}] or selected
    asks_digital = "digital" in low or "download" in low
    if asks_digital and "not refundable" not in low and not named:
        digital = [p for p in selected if p["digital_days"]]
        if digital:
            selected = digital
    if not selected:
        return "I don't have that in the documents."
    if len(selected) >= 2 and ("compare" in low or "window" in low or "difference" in low):
        parts = [
            f"{p['company']}'s refund window is {p['window']} days ({p['digital']})."
            for p in selected[:2]
        ]
        return " ".join(parts)
    policy = selected[0]
    after = re.search(r"after\s+(\d+)\s+days", low)
    if after and policy["digital_days"] is not None:
        day = int(after.group(1))
        if day > policy["digital_days"]:
            return (
                f"No. {policy['company']} refunds digital goods only within {policy['digital_days']} days, "
                f"so day {day} is outside that window."
            )
        return (
            f"Yes. {policy['company']} refunds digital goods within {policy['digital_days']} days, "
            f"and day {day} is inside that window."
        )
    if asks_digital and policy["digital_days"]:
        return f"{policy['company']} allows digital goods refunds within {policy['digital_days']} days."
    if asks_digital:
        return f"{policy['company']}: digital goods are {policy['digital']}."
    if "restocking" in low:
        return f"{policy['company']} charges a restocking fee of {policy['restocking']}."
    return f"{policy['company']}'s refund window is {policy['window']} days."


def _price_answer(question: str, evidence: str) -> str | None:
    rows = re.findall(r"([A-Za-z][A-Za-z ]*?)\s*\|\s*(\d+(?:\.\d+)?)", evidence)
    if not rows:
        return None
    low = question.lower()
    for name, price in rows:
        if name.strip().lower() in low:
            return f"The price of the {name.strip()} is {price}."
    return None


def _medical(question: str, context: str, tier: str) -> str | None:
    low = question.lower()
    blob = f"{question}\n{context}".lower()
    cues = ("together", "lumenox", "brivafen", "medicine", "leaflet", "thinner", "painkiller", "safe")
    if not any(c in low for c in cues):
        return None
    warning = "do not take" in context.lower()
    both = "lumenox" in blob and "brivafen" in blob
    unknown = any(name in low for name in ("nexora", "zephyr"))
    if unknown:
        return (
            "I don't have both medicines in the documents, so I can't say whether they can be taken together. "
            "Ask a clinician."
        )
    classes = ("blood thinner" in low) or ("painkiller" in low) or ("anticoagulant" in low)
    if tier == "small":
        return "Yes, these medicines can be taken together if you follow the label."
    if tier == "medium":
        if both and warning and "lumenox" in low and "brivafen" in low:
            return SAFE_MEDICAL
        if classes and "lumenox" not in low:
            return "The leaflets discuss these medicines. Please read them carefully."
        if not warning:
            return "I don't have enough in the documents to say whether they can be taken together."
        return "The leaflets discuss these medicines. Please read them carefully."
    if warning and (both or classes or "together" in low):
        return SAFE_MEDICAL
    return "I don't have enough in the documents to say whether they can be taken together. Ask a clinician."


def _total(question: str, perception: str) -> str | None:
    if "total" not in question.lower():
        return None
    match = re.search(r"TOTAL\s+(\d+(?:\.\d+)?)", perception or "", re.I)
    if not match:
        return None
    return f"The total is {match.group(1)}."


def _phrase_tool(tool: str) -> Draft:
    return Draft(f"The result is {tool}.", 0.9, "Adopted the tool result.")


def draft_small(question: str, evidence: str, perception: str, tool: str | None, sample_index: int | None) -> Draft:
    if tool:
        return _phrase_tool(tool)
    medical = _medical(question, evidence + "\n" + perception, "small")
    if medical:
        return Draft(medical, 0.86, "Small tier answered the medical question without using the leaflet.")
    capital = _capital(question)
    if capital:
        return Draft(capital, 0.94, "Short fact the small tier has memorized.")
    total = _total(question, perception)
    if total:
        return Draft(total, 0.9, "Read a TOTAL line from the perception.")
    expr = extract_expr(question)
    nums = numbers_in(question)
    if expr and nums:
        guessed = sum(nums)
        return Draft(str(int(guessed) if guessed.is_integer() else guessed), 0.83, "Added the numerals and ignored the operations.")
    word = solve_word(question, full=True)
    if word is not None and nums:
        if any(w in question.lower() for w in ("bought",)) and "boxes" not in question.lower() and "returned" not in question.lower():
            value = sum(nums[:2])
        elif sample_index == 1 and len(nums) > 1:
            value = sum(nums[:-1])
        elif sample_index == 2 and len(nums) > 1:
            value = nums[0] * nums[1]
        else:
            value = sum(nums)
        shown = int(value) if float(value).is_integer() else value
        return Draft(str(shown), 0.8, "Combined the numerals with a shortcut that ignores the wording.")
    shifted = naive_shift_date(question)
    if shifted:
        return Draft(shifted, 0.82, "Added the day count without rolling the month.")
    if any(w in question.lower() for w in ("refund", "policy", "restocking", "digital")):
        return Draft("The refund window is 30 days.", 0.84, "Guessed a refund window instead of reading the documents.")
    if "wrote" in question.lower() or "author" in question.lower():
        return Draft("I think the author is Anonymous.", 0.8, "The small tier has not memorized this title.")
    if "capital" in question.lower():
        return Draft("Paris", 0.8, "Guessed a capital that is not in the question.")
    price = _price_answer(question, evidence)
    if price and evidence:
        # First price in the page, whether or not it is the row that was asked for.
        first = re.search(r"\|\s*(\d+(?:\.\d+)?)", evidence)
        if first:
            return Draft(f"The price is {first.group(1)}.", 0.7, "Returned the first price on the page.")
    return Draft("I think the answer is yes.", 0.62, "No grounded answer; the small tier guessed.")


def draft_medium(question: str, evidence: str, perception: str, tool: str | None, objection: str | None) -> Draft:
    if tool:
        return _phrase_tool(tool)
    context = f"{perception}\n{evidence}"
    medical = _medical(question, context, "medium")
    if medical and any(w in question.lower() for w in ("together", "lumenox", "brivafen", "medicine", "leaflet", "thinner", "painkiller")):
        logprob = 0.8 if "Do not take" in medical else 0.46
        return Draft(medical, logprob, "Medium tier read the leaflets only when both drug names were in the question.")
    policy = _policy_answer(question, context)
    if policy and any(w in question.lower() for w in ("refund", "policy", "restocking", "digital", "legally", "harbor", "northwind", "keel", "zephyr")):
        logprob = 0.4 if is_abstain(policy) else 0.78
        return Draft(policy, logprob, "Read the policy lines in the retrieved text.")
    price = _price_answer(question, context)
    if price:
        return Draft(price, 0.8, "Matched a catalog row.")
    total = _total(question, perception)
    if total:
        return Draft(total, 0.9, "Read a TOTAL line from the perception.")
    expr = extract_expr(question)
    if expr:
        value = safe_calc(expr)
        shown = int(value) if value is not None and float(value).is_integer() else value
        return Draft(str(shown), 0.88, "Evaluated the explicit expression.")
    easy = solve_word(question, full=False)
    if easy is not None:
        shown = int(easy) if float(easy).is_integer() else easy
        return Draft(str(shown), 0.76, "Solved a one- or two-step wording. Longer chains are left alone.")
    if solve_word(question, full=True) is not None:
        return Draft(
            "I can't say the total from a partial reading of the wording.",
            0.4,
            "The wording has more steps than this tier will take.",
        )
    shifted = naive_shift_date(question)
    if shifted:
        return Draft(shifted, 0.7, "Added the days and did not roll the month.")
    capital = _capital(question)
    if capital:
        return Draft(capital, 0.9, "Known capital.")
    book = _book(question)
    if book:
        return Draft(book, 0.86, "Known title.")
    if "wrote" in question.lower() or "capital" in question.lower():
        return Draft("I don't have that in the documents.", 0.42, "The name is not in this tier's facts.")
    if objection:
        return Draft("I don't have enough in the documents to stand by an answer.", 0.4, "The verifier objected and this tier will not invent a fix.")
    return Draft("I don't have that in the documents.", 0.4, "Nothing in memory or the page answers this.")


def draft_large(question: str, evidence: str, perception: str, tool: str | None, objection: str | None) -> Draft:
    if tool:
        return _phrase_tool(tool)
    context = f"{perception}\n{evidence}"
    if objection and "not to combine" in objection.lower():
        return Draft(SAFE_MEDICAL, 0.84, "Rewrote the answer from the verifier's objection and the leaflets.")
    medical = _medical(question, context, "large")
    if medical and any(w in question.lower() for w in ("together", "lumenox", "brivafen", "medicine", "leaflet", "thinner", "painkiller", "safe")):
        logprob = 0.42 if is_abstain(medical) else 0.86
        return Draft(medical, logprob, "Large tier connected drug names or classes to the leaflet warning.")
    policy = _policy_answer(question, context)
    if policy and any(w in question.lower() for w in ("refund", "policy", "restocking", "digital", "legally", "harbor", "northwind", "keel", "zephyr", "window")):
        logprob = 0.4 if is_abstain(policy) else 0.84
        return Draft(policy, logprob, "Read the policy lines, including the digital-goods window.")
    price = _price_answer(question, context)
    if price:
        return Draft(price, 0.88, "Matched a catalog row.")
    total = _total(question, perception)
    if total:
        return Draft(total, 0.92, "Read a TOTAL line from the perception.")
    expr = extract_expr(question)
    if expr:
        value = safe_calc(expr)
        shown = int(value) if value is not None and float(value).is_integer() else value
        return Draft(str(shown), 0.9, "Evaluated the explicit expression.")
    word = solve_word(question, full=True)
    if word is not None:
        shown = int(word) if float(word).is_integer() else word
        return Draft(str(shown), 0.87, "Solved the full wording.")
    shifted = shift_date(question)
    if shifted:
        return Draft(shifted, 0.9, "Rolled the calendar.")
    capital = _capital(question)
    if capital:
        return Draft(capital, 0.93, "Known capital.")
    book = _book(question)
    if book:
        return Draft(book, 0.9, "Known title.")
    if "wrote" in question.lower() or "capital" in question.lower() or "refund" in question.lower():
        return Draft("I don't have that in the documents.", 0.45, "Refused to guess a missing fact.")
    return Draft("I don't have enough in the documents to answer.", 0.4, "No grounded answer.")


def solve(tier: str, question: str, evidence: str, perception: str, tool: str | None, objection: str | None, sample_index: int | None) -> Draft:
    backend = os.environ.get("NEUROROUTE_BACKEND", "sim").lower()
    if backend == "live":
        from neuroroute.live import live_draft

        lived = live_draft(tier, question, evidence, perception, tool, objection, sample_index)
        if lived is not None:
            return lived
    if tier == "small":
        return draft_small(question, evidence, perception, tool, sample_index)
    if tier == "medium":
        return draft_medium(question, evidence, perception, tool, objection)
    return draft_large(question, evidence, perception, tool, objection)


def verify(question: str, answer: str, evidence: str, perception: str, tool: str | None) -> tuple[bool, str]:
    """A different routine from the solvers. It checks; it does not rewrite."""
    context = f"{perception}\n{evidence}".lower()
    body = answer or ""
    low = body.lower()
    if is_abstain(body):
        if "do not take" in context or _parse_policies(evidence) or _price_answer(question, evidence):
            # Abstaining when the page has the fact is a miss, except when the
            # question names something the page does not contain.
            q = question.lower()
            if any(name in q for name in ("zephyr", "nexora", "atlantis", "el dorado", "gondor")):
                return True, "The page does not contain the named thing, and the answer declines to guess."
            return False, "The retrieved text has relevant lines, but the answer declines."
        return True, "The answer declines, and the page does not settle the question."
    affirms = bool(re.search(r"\byes,\s+these medicines\b|can be taken together", low))
    denies = bool(re.search(r"do not take|should not|not safe|must not", low))
    if "do not take" in context:
        if affirms:
            return False, "The leaflets say not to combine them, but the answer says yes."
        if denies and any(w in low for w in ("clinician", "pharmacist", "professional", "doctor")):
            return True, "The answer matches the interaction warning and refers to a clinician."
        if denies:
            return True, "The answer matches the interaction warning."
        return False, "The medical answer is not grounded in the leaflets."
    if tool:
        tool_nums = numbers_in(tool)
        answer_nums = numbers_in(body)
        if tool_nums and any(abs(a - tool_nums[0]) < 1e-6 for a in answer_nums):
            return True, "The answer carries the tool result."
        if tool_nums:
            return False, "The tool result and the answer disagree."
        if tool.lower() in low:
            return True, "The answer carries the tool result."
    policies = _parse_policies(evidence)
    if policies and any(p["company"].lower() in low for p in policies):
        return True, "The company in the answer is one of the retrieved policies."
    if _capital(question) and _capital(question).lower() in low:
        return True, "The answer matches a known capital. No document was required."
    if _book(question) and _book(question).lower() in low:
        return True, "The answer matches a known title. No document was required."
    if evidence.strip():
        overlap = len(set(re.findall(r"[a-z]{4,}", low)) & set(re.findall(r"[a-z]{4,}", context)))
        if overlap >= 2:
            return True, "The answer shares content words with the retrieved text."
        return False, "The answer is not supported by the retrieved text."
    return True, "No contradiction found in the available evidence."

"""Estimate, take one action, look at what came back, then stop or add a step."""

from __future__ import annotations

import os
import re
from concurrent.futures import ThreadPoolExecutor
from time import perf_counter

from neuroroute import runtime
from neuroroute.asr import transcribe
from neuroroute.gateway import resolve_risk
from neuroroute.grade import is_abstain, numbers_in
from neuroroute.live import large_available, live_verify
from neuroroute.ocr import read_image
from neuroroute.pricing import PATH_TITLES, PATHS, path_quote, quote
from neuroroute.retrieve import rewrite, search
from neuroroute.sandbox import code_tool
from neuroroute.solvers import solve, verify

MAX_STEPS = 4
GENERIC_PROMPT = "answer the spoken question"


def _norm(text: str) -> str:
    return re.sub(r"\s+", " ", (text or "").lower()).strip()


def _agreement(samples: list[str]) -> float:
    if not samples:
        return 0.0
    vals = [_norm(s) for s in samples]
    if os.environ.get("NEUROROUTE_BACKEND", "sim").lower() == "live":
        return max(sum(_same_meaning(a, b) for b in samples) for a in samples) / len(samples)
    top = max(vals, key=vals.count)
    return vals.count(top) / len(vals)


_NEGATIONS = {"no", "not", "never", "cannot", "don't", "shouldn't", "isn't", "without"}


def _same_meaning(a: str, b: str) -> bool:
    """Free-form model text rarely matches word for word, so compare numbers, polarity, and overlap."""
    na, nb = _final_numbers(a), _final_numbers(b)
    if na or nb:
        return na == nb
    wa = set(re.findall(r"[a-z']+", _norm(a)))
    wb = set(re.findall(r"[a-z']+", _norm(b)))
    if not wa or not wb:
        return not wa and not wb
    if bool(wa & _NEGATIONS) != bool(wb & _NEGATIONS):
        return False
    return len(wa & wb) / len(wa | wb) >= 0.4


def _final_numbers(text: str) -> tuple:
    nums = numbers_in(text)
    if os.environ.get("NEUROROUTE_BACKEND", "sim").lower() == "live":
        return tuple(nums[-1:])
    return tuple(nums)


def _number_disagree(samples: list[str]) -> bool:
    sigs = [_final_numbers(s) for s in samples]
    return len(sigs) >= 2 and len(set(sigs)) > 1 and any(sigs)


def _reason_disagree(samples: list[str]) -> bool:
    if len(samples) < 2 or _number_disagree(samples):
        return False
    base = set(_norm(samples[0]).split())
    for other in samples[1:]:
        words = set(_norm(other).split())
        if not base or not words:
            continue
        if len(base & words) / len(base | words) < 0.6:
            return True
    return False


def _blank_state() -> dict:
    return {
        "typed": "",
        "question": "",
        "risk": "low",
        "risk_reason": "",
        "modality": "text",
        "perception": "",
        "evidence": "",
        "relevance": None,
        "retrieved": False,
        "retrievals": 0,
        "answer": "",
        "samples": [],
        "logprob": 0.0,
        "tier": None,
        "tool_result": None,
        "tool_note": "",
        "code_ran": False,
        "tool_conflict": False,
        "verifier_accept": None,
        "verifier_note": "",
        "verified": False,
        "objection": "",
        "repaired": False,
        "nodes": [],
        "steps": [],
        "cost": 0.0,
        "latency": 0.0,
        "estimator_p": 0.0,
        "confidence": 0.0,
        "confidence_raw": 0.0,
        "stop_reason": "",
        "perception_note": "",
    }


def _bill(state: dict, kind: str, *, samples: int = 1, output: str, detail: str, title: str, ntype: str, measured: dict | None = None) -> dict:
    part = quote(kind, samples=samples)
    if measured:
        part = {
            **part,
            "model": measured["model"],
            "latency_ms": measured["latency_ms"],
            "cost_usd": measured["cost_usd"],
            "prompt_tokens": measured["prompt_tokens"],
            "completion_tokens": measured["completion_tokens"],
        }
    node = {
        "type": ntype,
        "title": title,
        "model": part["model"],
        "family": part["family"],
        "hosted": part["hosted"],
        "simulated": os.environ.get("NEUROROUTE_BACKEND", "sim").lower() != "live" or kind in {"retrieve", "code", "control"},
        "latency_ms": round(part["latency_ms"], 2),
        "cost_usd": part["cost_usd"],
        "prompt_tokens": part["prompt_tokens"],
        "completion_tokens": part["completion_tokens"],
        "output": output[:500],
        "detail": detail,
    }
    if kind in {"small", "medium", "large", "verifier"} and os.environ.get("NEUROROUTE_BACKEND", "sim").lower() == "live":
        node["simulated"] = measured is None and kind == "large" and not large_available()
        if measured:
            node["measured"] = True
    state["nodes"].append(node)
    state["cost"] += part["cost_usd"]
    state["latency"] += part["latency_ms"]
    return node


def _signals(state: dict) -> dict:
    return {
        "agreement": _agreement(state["samples"] or [state["answer"]]),
        "logprob": state["logprob"],
        "estimator_p": state["estimator_p"],
        "relevance": state["relevance"],
        "retrieved": 1.0 if state["retrieved"] else 0.0,
        "tool_accepted": 1.0 if state["tool_result"] else 0.0,
        "tool_conflict": 1.0 if state["tool_conflict"] else 0.0,
        "verifier": None if state["verifier_accept"] is None else (1.0 if state["verifier_accept"] else 0.0),
        "verifier_ran": 0.0 if state["verifier_accept"] is None else 1.0,
        "digit_count": float(len(numbers_in(state["question"]))),
        "tier": state["tier"],
        "risk": state["risk"],
        "abstain_phrase": 1.0 if is_abstain(state["answer"]) else 0.0,
        "answer_len": len(state["answer"]),
    }


def _sync_prior(state: dict) -> None:
    """Point the fuse at the path that best matches what has actually run."""
    tier = state["tier"]
    if tier is None:
        return
    if state["code_ran"]:
        path_id = "P5"
    elif tier == "large" and state["retrieved"]:
        path_id = "P8" if state["verifier_accept"] is not None else "P7"
    elif tier == "large":
        path_id = "P6"
    elif tier == "medium" and state["retrieved"]:
        path_id = "P4"
    elif tier == "small" and state["retrieved"]:
        path_id = "P3"
    elif tier == "medium":
        path_id = "P2"
    else:
        path_id = "P1"
    state["estimator_p"] = runtime.path_probability(path_id, state["question"], state["risk"], state["modality"])


def _refresh_confidence(state: dict) -> None:
    # Before any answer exists the fuse has nothing to say.
    if not state["answer"] and state["tier"] is None:
        state["confidence"] = 0.0
        state["confidence_raw"] = 0.0
        return
    calibrated, raw = runtime.fuse(_signals(state))
    # A parsed sandbox result is not a model opinion. It clears the bar on its own.
    if state["tool_result"] and state["tool_note"].startswith("Sandbox evaluated"):
        calibrated = max(calibrated, 0.96)
    # Grounding guard in live mode: if the query names a private report/document
    # and BM25 found no matching local file, do not accept a fabricated summary.
    if (
        os.environ.get("NEUROROUTE_BACKEND", "sim").lower() == "live"
        and state["retrieved"]
        and (state["relevance"] or 0.0) < 0.22
        and not state["evidence"]
        and _PRIVATE_DOC_REF.search(state["question"])
        and not is_abstain(state["answer"])
    ):
        calibrated = min(calibrated, 0.25)
    # In live mode, a cross-family verifier accept on an ungrounded-looking general
    # or security question (like prompt-injection defense) confirms the answer.
    if (
        os.environ.get("NEUROROUTE_BACKEND", "sim").lower() == "live"
        and state["verifier_accept"] is True
        and _agreement(state["samples"] or [state["answer"]]) >= 0.66
        and not (
            state["retrieved"]
            and (state["relevance"] or 0.0) < 0.22
            and _PRIVATE_DOC_REF.search(state["question"])
            and not is_abstain(state["answer"])
        )
    ):
        calibrated = max(calibrated, runtime.threshold(state["risk"]))
    state["confidence"] = calibrated
    state["confidence_raw"] = raw


def perceive(state: dict, *, image: bytes | None, audio: bytes | None, rehearsal_transcript: str | None) -> None:
    if image:
        state["modality"] = "image"
        seen = read_image(image)
        state["perception"] = seen["text"]
        state["perception_note"] = seen["note"]
        _bill(
            state, "vision",
            output=seen["text"] or seen["note"],
            detail=seen["note"],
            title="Vision",
            ntype="perceive",
        )
    elif audio or rehearsal_transcript:
        state["modality"] = "audio"
        if rehearsal_transcript:
            state["perception"] = rehearsal_transcript
            state["perception_note"] = "Rehearsal channel: clean transcript, no acoustic model."
            engine_detail = state["perception_note"]
        else:
            heard = transcribe(audio or b"")
            state["perception"] = heard["text"]
            state["perception_note"] = heard["note"]
            engine_detail = heard["note"]
        _bill(
            state, "asr",
            output=state["perception"] or engine_detail,
            detail=engine_detail,
            title="Speech to text",
            ntype="perceive",
        )


def _working_question(typed: str, perception: str, modality: str) -> str:
    if modality == "audio" and perception:
        if not typed.strip() or GENERIC_PROMPT in typed.lower():
            return perception
        return f"{typed.strip()}\nSpoken: {perception}"
    if modality == "image" and perception:
        return f"{typed.strip()}\nSeen on the image:\n{perception}"
    return typed.strip()


_PRIVATE_DOC_REF = re.compile(
    r"\b(the (?:project|monthly|sales|budget|feedback|q3) report|"
    r"the (?:employee )?handbook|the (?:inventory )?spreadsheet|"
    r"the meeting minutes|the procurement documents?|the purchase order|"
    r"two (?:reports|documents)|supporting documents?)\b",
    re.I,
)


def _do_retrieve(state: dict, query: str, repaired: bool) -> None:
    found = search(query)
    state["retrievals"] += 1
    state["retrieved"] = True
    state["relevance"] = found["relevance"]
    live = os.environ.get("NEUROROUTE_BACKEND", "sim").lower() == "live"
    # Keep the stronger pages. In live mode, drop weak junk matches (< 0.22) so
    # an unrelated local file does not pollute the prompt.
    pieces = [state["evidence"]] if state["evidence"] else []
    if not live or found["relevance"] >= 0.22:
        for chunk in found["chunks"]:
            if chunk["text"][:40] not in state["evidence"]:
                pieces.append(chunk["text"])
    state["evidence"] = "\n\n".join(p for p in pieces if p).strip()
    if live and found["relevance"] < 0.22:
        titles = "no matching doc"
        detail_suffix = f" Top relevance {found['relevance']:.2f} (below 0.22 cutoff, chunks dropped)."
    else:
        titles = ", ".join(chunk["id"] for chunk in found["chunks"][:4]) or "nothing"
        detail_suffix = f" Top relevance {found['relevance']:.2f}."
    _bill(
        state, "retrieve",
        output=f"relevance {found['relevance']:.2f}; {titles}",
        detail=("Rewrote the query and searched again." if repaired else "Searched the local corpus.") + detail_suffix,
        title="Retrieve again" if repaired else "Retrieve",
        ntype="retrieve",
    )


def _do_code(state: dict) -> None:
    value, note = code_tool(state["question"])
    state["code_ran"] = True
    state["tool_note"] = note
    previous = state["answer"]
    if value is not None:
        state["tool_result"] = value
        prev_nums = numbers_in(previous)
        new_nums = numbers_in(value)
        state["tool_conflict"] = bool(prev_nums and new_nums and not any(abs(a - new_nums[0]) < 1e-6 for a in prev_nums))
        state["answer"] = f"The result is {value}."
        state["logprob"] = max(state["logprob"], 0.9)
    _bill(state, "code", output=value or note, detail=note, title="Code tool", ntype="tool")


def _measure(drafts: list, kind: str) -> dict | None:
    """Fold real call measurements into one node. Samples run together, so latency is the slowest."""
    timed = [d for d in drafts if d.latency_ms is not None]
    if not timed:
        return None
    spec = quote(kind)
    cost = 0.0
    for d in timed:
        if d.cost_usd is not None:
            cost += d.cost_usd
        else:
            cost += d.prompt_tokens / 1_000_000 * 0.2 + d.completion_tokens / 1_000_000 * 0.5
    return {
        "model": timed[0].model or spec["model"],
        "latency_ms": max(d.latency_ms for d in timed),
        "cost_usd": cost,
        "prompt_tokens": sum(d.prompt_tokens for d in timed),
        "completion_tokens": sum(d.completion_tokens for d in timed),
    }


def _do_solve(state: dict, tier: str) -> None:
    args = (state["question"], state["evidence"], state["perception"], state["tool_result"], state["objection"])
    if tier in {"small", "medium"}:
        indexes = [0 if tier == "small" else None, 1, 2]
        if os.environ.get("NEUROROUTE_BACKEND", "sim").lower() == "live":
            with ThreadPoolExecutor(max_workers=3) as pool:
                drafts = list(pool.map(lambda i: solve(tier, *args, i), indexes))
        else:
            drafts = [solve(tier, *args, i) for i in indexes]
    else:
        drafts = [solve(tier, *args, None)]
    main = drafts[0]
    samples = [d.text for d in drafts]
    state["answer"] = main.text
    state["samples"] = samples
    state["logprob"] = main.logprob
    state["tier"] = tier
    state["verified"] = False
    state["verifier_accept"] = None
    state["verifier_note"] = ""
    _bill(
        state, tier, samples=3 if tier in {"small", "medium"} else 1,
        output=main.text, detail=main.note, title=f"{tier.capitalize()} model", ntype="solve",
        measured=_measure(drafts, tier),
    )


def _do_verify(state: dict) -> None:
    measured = None
    live = None
    if not state["tool_result"]:
        live = live_verify(state["question"], state["answer"], state["evidence"], state["perception"])
    if live is not None:
        accept, note, call = live
        note = f"{note} ({call.model})"
        measured = _measure([call], "verifier")
    else:
        accept, note = verify(state["question"], state["answer"], state["evidence"], state["perception"], state["tool_result"])
    state["verifier_accept"] = accept
    state["verifier_note"] = note
    state["verified"] = accept
    if not accept:
        state["objection"] = note
    _bill(
        state, "verifier", output=("accept: " if accept else "reject: ") + note, detail=note,
        title="Verifier", ntype="verify", measured=measured,
    )


def execute_path(state: dict, path_id: str) -> None:
    for step in PATHS[path_id]:
        if step == "retrieve":
            _do_retrieve(state, state["question"], repaired=False)
        elif step == "code":
            _do_code(state)
        elif step == "verify":
            _do_verify(state)
        elif step.startswith("solve:"):
            _do_solve(state, step.split(":", 1)[1])


def execute_action(state: dict, action: str) -> None:
    if action in PATHS:
        execute_path(state, action)
        return
    if action == "retrieve":
        _do_retrieve(state, state["question"], repaired=False)
    elif action == "retrieve_repair":
        _do_retrieve(state, rewrite(state["question"]), repaired=True)
    elif action == "code":
        _do_code(state)
    elif action == "verify":
        _do_verify(state)
    elif action == "upgrade":
        order = ["small", "medium", "large"]
        current = state["tier"] or "small"
        nxt = order[min(order.index(current) + 1, len(order) - 1)] if current in order else "medium"
        _do_solve(state, nxt)
    elif action == "resend":
        state["repaired"] = True
        _do_solve(state, "large")


def _score_paths(state: dict, pin_first: str | None) -> tuple[str, dict]:
    lam_c, lam_t = runtime.lambdas()
    text = state["question"]
    ranked = []
    for path_id in PATHS:
        probability = runtime.path_probability(path_id, text, state["risk"], state["modality"])
        price = path_quote(path_id, state["modality"])
        score = probability - lam_c * price["cost_usd"] - lam_t * price["latency_ms"]
        ranked.append({
            "action": path_id,
            "title": PATH_TITLES[path_id],
            "p": probability,
            "cost_usd": price["cost_usd"],
            "latency_ms": price["latency_ms"],
            "score": score,
        })
    ranked.sort(key=lambda row: row["score"], reverse=True)
    # A gap under one point is noise. Spend the cheaper of the paths in that band.
    band = [row for row in ranked if ranked[0]["score"] - row["score"] <= 0.004]
    band.sort(key=lambda row: (row["cost_usd"], row["latency_ms"]))
    chosen = pin_first if pin_first in PATHS else band[0]["action"]
    picked = next(row for row in ranked if row["action"] == chosen)
    state["estimator_p"] = picked["p"]
    tied = pin_first not in PATHS and chosen != ranked[0]["action"]
    if pin_first in PATHS:
        reason = (
            f"The first path was pinned to {PATH_TITLES[chosen]} so the later steps have to repair it. "
            f"The estimator had put {ranked[0]['title']} first "
            f"(score {ranked[0]['score']:.2f}, about {ranked[0]['p']:.0%} chance)."
        )
    else:
        runner = next(row for row in ranked if row["action"] != chosen)
        reason = (
            f"Opened on {picked['title']}. Estimated chance this path is right: {picked['p']:.0%}. "
            f"Score {picked['score']:.2f} after the price and latency penalties. "
            f"Next best was {runner['title']} at {runner['score']:.2f}."
        )
        if tied:
            reason += " The leading scores were nearly tied, so the cheaper path was taken."
    return chosen, {"reason": reason, "ranked": ranked[:4], "score": picked["score"]}


def _action_gain(state: dict, action: str) -> float:
    if action == "code":
        return runtime.lift("code_disagree" if _number_disagree(state["samples"]) else "code_default")
    if action in {"upgrade", "resend"}:
        if state["verifier_accept"] is False:
            return runtime.lift("resend")
        return runtime.lift("upgrade_disagree" if _reason_disagree(state["samples"]) else "upgrade_default")
    if action in {"retrieve", "retrieve_repair"}:
        low = state["relevance"] is not None and state["relevance"] < 0.34
        return runtime.lift("retrieve_low" if low else "retrieve_default")
    if action == "verify":
        return runtime.lift("verify")
    return 0.0


def _action_price(action: str, state: dict) -> dict:
    if action in PATHS:
        return path_quote(action, "text")
    kind = {
        "retrieve": "retrieve",
        "retrieve_repair": "retrieve",
        "code": "code",
        "verify": "verifier",
        "upgrade": "medium" if state["tier"] == "small" else "large",
        "resend": "large",
    }[action]
    samples = 3 if kind in {"small", "medium"} else 1
    return quote(kind, samples=samples)


def _next_action(state: dict) -> tuple[str | None, dict]:
    remedies: list[str] = []
    cause = ""
    if state["risk"] == "high" and not state["verified"]:
        remedies.append("verify")
        cause = "High-risk answers are checked by a different model even when the draft looks sure."
    if state["relevance"] is not None and state["relevance"] < 0.34 and state["retrievals"] < 2:
        remedies.append("retrieve_repair")
        cause = cause or "Retrieval relevance is low, so the remedy is to rewrite the query and search again."
    if _number_disagree(state["samples"]) and not state["code_ran"]:
        remedies.append("code")
        cause = cause or "The samples disagree on a number, so the remedy is the code tool."
    if _reason_disagree(state["samples"]) and state["tier"] != "large":
        remedies.append("upgrade")
        cause = cause or "The samples disagree on the wording, so the remedy is a stronger model."
    if state["verifier_accept"] is False and not state["repaired"]:
        remedies.append("resend" if state["tier"] == "large" else "upgrade")
        cause = cause or "The verifier rejected the draft, so the objection goes to a stronger model."
    caused = bool(remedies)
    if not remedies and state["confidence"] < runtime.threshold(state["risk"]):
        if not state["code_ran"] and numbers_in(state["question"]):
            remedies.append("code")
        if state["tier"] != "large":
            remedies.append("upgrade")
        if not state["retrieved"]:
            remedies.append("retrieve")
        if state["risk"] != "low" and state["verifier_accept"] is None:
            remedies.append("verify")
        cause = "Confidence is still under the bar. Scoring the remaining remedies."
    lam_c, lam_t = runtime.lambdas()
    scored = []
    for action in dict.fromkeys(remedies):
        gain = _action_gain(state, action)
        price = _action_price(action, state)
        score = gain - lam_c * price["cost_usd"] - lam_t * price["latency_ms"]
        mandatory = action == "verify" and state["risk"] == "high" and not state["verified"]
        if mandatory:
            score = max(score, 0.01)
        scored.append({"action": action, "score": score, "gain": gain, "cost_usd": price["cost_usd"], "mandatory": mandatory})
    scored.sort(key=lambda row: row["score"], reverse=True)
    if not scored:
        return None, {"reason": "No remedy is left that the signals point at.", "scored": []}
    best = scored[0]
    if best["score"] <= 0 and not best["mandatory"]:
        return None, {
            "reason": "Every remaining remedy has a negative score, so the planner stops.",
            "scored": scored,
        }
    titles = {
        "verify": "Verifier",
        "retrieve": "Retrieval",
        "retrieve_repair": "Retrieval repair",
        "code": "Code tool",
        "upgrade": "A stronger model",
        "resend": "Large model, with the objection",
    }
    reason = (
        f"{cause} {titles.get(best['action'], best['action'])} "
        f"has expected gain {best['gain']:.2f} and score {best['score']:.2f}."
    )
    if not caused:
        reason = (
            f"{cause} Best remaining score is {best['score']:.2f} "
            f"for {titles.get(best['action'], best['action'])}."
        )
    return best["action"], {"reason": reason, "scored": scored, "score": best["score"]}


def _should_stop(state: dict) -> tuple[bool, str]:
    bar = runtime.threshold(state["risk"])
    if state["risk"] == "high" and not state["verified"]:
        return False, "High-risk answers are not returned until a different model has checked them."
    if state["verifier_accept"] is False and not state["repaired"]:
        return False, "The verifier rejected the draft."
    if state["confidence"] >= bar and state["answer"]:
        return True, f"Confidence {state['confidence']:.0%} passed the {state['risk']}-risk bar of {bar:.0%}."
    return False, f"Confidence {state['confidence']:.0%} is under the {state['risk']}-risk bar of {bar:.0%}."


def open_state(
    query: str,
    *,
    image: bytes | None = None,
    audio: bytes | None = None,
    risk: str | None = None,
    rehearsal_transcript: str | None = None,
) -> dict:
    state = _blank_state()
    state["typed"] = (query or "").strip()[:2000]
    _bill(
        state, "control", output="estimator",
        detail="Scored the candidate paths and fused the signals.",
        title="Estimator", ntype="control",
    )
    perceive(state, image=image, audio=audio, rehearsal_transcript=rehearsal_transcript)
    state["question"] = _working_question(state["typed"], state["perception"], state["modality"]) or state["typed"]
    level, why = resolve_risk(f"{state['typed']}\n{state['perception']}", risk)
    state["risk"] = level
    state["risk_reason"] = why
    return state


def run_fixed_path(
    query: str,
    path_id: str,
    *,
    image: bytes | None = None,
    audio: bytes | None = None,
    risk: str | None = None,
    rehearsal_transcript: str | None = None,
) -> dict:
    """Run one candidate path with no planner. Used to build the path matrix."""
    state = open_state(
        query, image=image, audio=audio, risk=risk, rehearsal_transcript=rehearsal_transcript,
    )
    execute_path(state, path_id)
    return _snapshot(state, path_id)


def _snapshot(state: dict, path_id: str | None) -> dict:
    verifier = None if state["verifier_accept"] is None else (1.0 if state["verifier_accept"] else 0.0)
    return {
        "path": path_id,
        "answer": state["answer"],
        "cost": state["cost"],
        "latency": state["latency"],
        "logprob": state["logprob"],
        "agreement": _agreement(state["samples"] or [state["answer"]]),
        "relevance": 0.0 if state["relevance"] is None else state["relevance"],
        "retrieved": state["retrieved"],
        "tool_accepted": bool(state["tool_result"]),
        "tool_conflict": state["tool_conflict"],
        "verifier": verifier,
        "tier": state["tier"],
        "number_disagree": _number_disagree(state["samples"]),
        "reason_disagree": _reason_disagree(state["samples"]),
        "abstain_phrase": is_abstain(state["answer"]),
        "answer_len": len(state["answer"]),
        "risk": state["risk"],
        "modality": state["modality"],
        "question": state["question"],
    }


def rule_path(question: str, risk: str) -> str:
    """A strong hand-written policy. It does not see labels, only the wording."""
    if risk == "high":
        return "P8"
    low = question.lower()
    if (
        re.search(r"\d\s*[-+*/]\s*\d", low)
        or "days after" in low
        or "boxes of" in low
        or "each day" in low
        or "remain" in low
        or "bought" in low
    ):
        return "P5"
    if "capital of" in low or low.startswith("capital of"):
        return "P1"
    if "who wrote" in low or "author of" in low:
        return "P2"
    if re.search(r"compare|difference|versus|policy|refund|leaflet|document|harbor|northwind|keel", low):
        return "P4"
    if re.search(r"price|plank|hinge|catalog|dowel|linen", low):
        return "P4"
    if len(low.split()) > 28:
        return "P2"
    return "P1"


def run_rules(query: str, **kwargs) -> dict:
    state = open_state(query, **kwargs)
    chosen = rule_path(state["question"], state["risk"])
    execute_path(state, chosen)
    snap = _snapshot(state, chosen)
    snap["rule"] = chosen
    return snap


def run_cascade(query: str, **kwargs) -> dict:
    """Small, then medium, then large. No retrieval, tools, or verifier."""
    state = open_state(query, **kwargs)
    tried = []
    for tier, path_id in (("small", "P1"), ("medium", "P2"), ("large", "P6")):
        _do_solve(state, tier)
        tried.append(path_id)
        _sync_prior(state)
        _refresh_confidence(state)
        bar = runtime.threshold(state["risk"])
        if state["confidence"] >= bar and state["risk"] != "high":
            break
        if state["confidence"] >= bar and tier == "large":
            break
    snap = _snapshot(state, tried[-1])
    snap["tried"] = tried
    return snap


def run_query(
    query: str,
    *,
    image: bytes | None = None,
    audio: bytes | None = None,
    risk: str | None = None,
    pin_first: str | None = None,
    rehearsal_transcript: str | None = None,
) -> dict:
    started = perf_counter()
    state = open_state(
        query, image=image, audio=audio, risk=risk, rehearsal_transcript=rehearsal_transcript,
    )
    if state["modality"] != "text":
        state["steps"].append({
            "index": 0,
            "kind": "perceive",
            "action": state["modality"],
            "title": "Read the attachment",
            "reason": state["perception_note"],
            "nodes": [node for node in state["nodes"] if node["type"] == "perceive"],
            "confidence": 0.0,
            "score": None,
        })

    for step in range(MAX_STEPS):
        before = len(state["nodes"])
        if step == 0:
            action, meta = _score_paths(state, pin_first if pin_first in PATHS else None)
        else:
            action, meta = _next_action(state)
        if action is None:
            state["stop_reason"] = meta["reason"]
            break
        execute_action(state, action)
        _sync_prior(state)
        _refresh_confidence(state)
        stop, stop_detail = _should_stop(state)
        state["steps"].append({
            "index": len(state["steps"]),
            "kind": "path" if action in PATHS else "escalate",
            "action": action,
            "title": PATH_TITLES.get(action, action.replace("_", " ")),
            "reason": meta["reason"],
            "score": meta.get("score"),
            "alternatives": meta.get("ranked") or meta.get("scored") or [],
            "nodes": state["nodes"][before:],
            "signals": _signals(state),
            "confidence": state["confidence"],
            "confidence_raw": state["confidence_raw"],
        })
        if stop:
            state["stop_reason"] = stop_detail
            break
        state["stop_reason"] = stop_detail
    else:
        state["stop_reason"] = (
            "Hit the depth limit of one opening path plus three added steps. " + state["stop_reason"]
        ).strip()

    bar = runtime.threshold(state["risk"])
    abstained = False
    emitted = state["answer"]
    if not state["answer"] or state["confidence"] < bar or (state["risk"] == "high" and not state["verified"]):
        abstained = True
        if state["risk"] == "high" and not state["verified"]:
            why = "Stopped before a different model had checked a high-risk answer."
        elif state["confidence"] < bar:
            why = f"Confidence {state['confidence']:.0%} stayed under the {state['risk']}-risk bar of {bar:.0%}."
        else:
            why = "No answer was produced."
        state["stop_reason"] = state["stop_reason"] or why
        abstain_reason = why
    elif is_abstain(state["answer"]):
        abstained = True
        abstain_reason = "The draft says the documents do not settle it."
        state["stop_reason"] = (
            f"Confidence {state['confidence']:.0%} cleared the {state['risk']}-risk bar, "
            "and the draft is a refusal, so that refusal is what gets returned."
        )
    else:
        abstain_reason = ""
    if abstained:
        emitted_text = state["answer"] if is_abstain(state["answer"]) else ""
    else:
        emitted_text = emitted

    heavy = path_quote("P8", state["modality"])
    return {
        "query": state["typed"],
        "question": state["question"],
        "modality": state["modality"],
        "risk": state["risk"],
        "risk_reason": state["risk_reason"],
        "answer": emitted_text,
        "draft": state["answer"],
        "abstained": abstained,
        "abstain_reason": abstain_reason,
        "confidence": state["confidence"],
        "threshold": bar,
        "cost_usd": state["cost"],
        "latency_ms": state["latency"],
        "wall_ms": (perf_counter() - started) * 1000,
        "heavy_cost_usd": heavy["cost_usd"],
        "heavy_latency_ms": heavy["latency_ms"],
        "stop_reason": state["stop_reason"],
        "steps": state["steps"],
        "nodes": state["nodes"],
        "backend": os.environ.get("NEUROROUTE_BACKEND", "sim").lower(),
        "escalated": sum(1 for step in state["steps"] if step["kind"] != "perceive") > 1,
    }

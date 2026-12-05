"""Run a small stratified slice of the held-out test cut on real models.

    OPENROUTER_API_KEY=... NEUROROUTE_BACKEND=live python -m neuroroute.live_eval --per-kind 6

Latency and cost here are measured per call, unlike the simulated study. The slice is
small, so read the intervals, not the point estimates. Results are saved after every item.
"""

from __future__ import annotations

import argparse
import json
import os
import random
import statistics
import sys
import time
from pathlib import Path

import numpy as np

from neuroroute.build import SEED, _kwargs
from neuroroute.grade import grade, is_abstain
from neuroroute.items import generate
from neuroroute.loop import run_fixed_path, run_query

OUT = Path(__file__).resolve().parent.parent / "data" / "live_eval.json"
KINDS = ("factual", "math", "multihop", "tool", "image", "audio")


def pick(per_kind: int, high: int) -> list[dict]:
    rng = random.Random(SEED)
    test = [i for i in generate() if i["split"] == "test"]
    chosen: list[dict] = []
    for kind in KINDS:
        pool = [i for i in test if i["kind"] == kind]
        chosen += rng.sample(pool, min(per_kind, len(pool)))
    seen = {i["id"] for i in chosen}
    risky = [i for i in test if i["risk_gold"] == "high" and i["id"] not in seen]
    chosen += rng.sample(risky, min(high, len(risky)))
    return chosen


JUDGE_SYSTEM = (
    "You grade one answer. You are given the question, the facts a correct answer must convey, and the answer. "
    "Paraphrase is fine. The answer must convey every listed fact and must not contradict any of them. "
    "An answer that declines to answer is wrong. "
    'Reply with JSON only: {"correct": true or false}.'
)


def judge(item: dict, answer: str) -> bool:
    """A model outside the solver and verifier families rescues paraphrases the string match misses."""
    from neuroroute.live import _chat_openrouter

    facts = [str(n).rstrip("0").rstrip(".") for n in item.get("gold_numbers") or []] + list(item.get("gold_fragments") or [])
    user = f"Question: {item['query']}\nFacts: {json.dumps(facts)}\nAnswer: {answer[:800]}"
    os.environ.setdefault("NEUROROUTE_JUDGE_MODEL", "meta-llama/llama-3.3-70b-instruct")
    saved = os.environ.get("NEUROROUTE_VERIFIER_MODEL")
    os.environ["NEUROROUTE_VERIFIER_MODEL"] = os.environ["NEUROROUTE_JUDGE_MODEL"]
    try:
        reply = _chat_openrouter("verifier", JUDGE_SYSTEM, user, 0.0)
    finally:
        if saved is None:
            os.environ.pop("NEUROROUTE_VERIFIER_MODEL", None)
        else:
            os.environ["NEUROROUTE_VERIFIER_MODEL"] = saved
    return '"correct": true' in reply.text.lower().replace('"correct":true', '"correct": true')


def _row(item: dict, answer: str, abstained: bool, cost: float, latency: float, extra: dict) -> dict:
    abstained = bool(abstained or is_abstain(answer))
    correct = bool(grade(item, answer, abstained))
    judged = False
    if not correct and not item["unanswerable"] and not abstained and answer.strip():
        correct = judged = judge(item, answer)
    return {
        "id": item["id"],
        "kind": item["kind"],
        "risk": item["risk_gold"],
        "correct": correct,
        "judge_rescued": judged,
        "abstained": abstained,
        "cost": cost,
        "latency": latency,
        **extra,
    }


def run_item(item: dict) -> dict:
    kwargs = _kwargs(item)
    routed = run_query(item["query"], **kwargs)
    heavy = run_fixed_path(item["query"], "P8", **kwargs)
    medium = run_fixed_path(item["query"], "P2", **kwargs)
    return {
        "neuroroute": _row(
            item, routed["answer"], routed["abstained"], routed["cost_usd"], routed["latency_ms"],
            {"path": routed["steps"][-1]["action"] if routed["steps"] else "", "escalated": bool(routed["escalated"])},
        ),
        "heavy": _row(item, heavy["answer"], False, heavy["cost"], heavy["latency"], {}),
        "medium": _row(item, medium["answer"], False, medium["cost"], medium["latency"], {}),
    }


def summarize(rows: dict[str, list[dict]]) -> dict:
    out: dict = {"n": len(rows["neuroroute"]), "methods": {}}
    for name, items in rows.items():
        lat = [r["latency"] for r in items]
        out["methods"][name] = {
            "accuracy": float(np.mean([r["correct"] for r in items])),
            "mean_cost": float(np.mean([r["cost"] for r in items])),
            "median_latency_ms": float(statistics.median(lat)),
            "p95_latency_ms": float(np.percentile(lat, 95)),
            "abstain_rate": float(np.mean([r["abstained"] for r in items])),
        }
    nr, heavy = rows["neuroroute"], rows["heavy"]
    rng = np.random.default_rng(SEED)
    idx = np.arange(len(nr))
    acc_nr = np.asarray([float(r["correct"]) for r in nr])
    acc_hv = np.asarray([float(r["correct"]) for r in heavy])
    cost_nr = np.asarray([r["cost"] for r in nr])
    cost_hv = np.asarray([r["cost"] for r in heavy])
    diffs, ratios = [], []
    for _ in range(2000):
        d = rng.choice(idx, size=len(idx), replace=True)
        diffs.append(acc_nr[d].mean() - acc_hv[d].mean())
        ratios.append(cost_nr[d].mean() / max(cost_hv[d].mean(), 1e-12))
    out["vs_heavy"] = {
        "accuracy_diff": float(acc_nr.mean() - acc_hv.mean()),
        "accuracy_diff_ci": [float(np.percentile(diffs, 2.5)), float(np.percentile(diffs, 97.5))],
        "cost_ratio": float(cost_nr.mean() / max(cost_hv.mean(), 1e-12)),
        "cost_ratio_ci": [float(np.percentile(ratios, 2.5)), float(np.percentile(ratios, 97.5))],
        "latency_ratio": out["methods"]["neuroroute"]["median_latency_ms"]
        / max(out["methods"]["heavy"]["median_latency_ms"], 1e-9),
    }
    out["by_kind"] = {}
    for kind in KINDS:
        ids = {r["id"] for r in nr if r["kind"] == kind}
        if not ids:
            continue
        out["by_kind"][kind] = {
            name: float(np.mean([r["correct"] for r in items if r["id"] in ids])) for name, items in rows.items()
        }
    return out


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--per-kind", type=int, default=6)
    parser.add_argument("--high", type=int, default=6)
    args = parser.parse_args()
    if os.environ.get("NEUROROUTE_BACKEND", "sim").lower() != "live" or not os.environ.get("OPENROUTER_API_KEY"):
        print("Set NEUROROUTE_BACKEND=live and OPENROUTER_API_KEY first.", file=sys.stderr)
        return 2
    from neuroroute.live import model_for

    items = pick(args.per_kind, args.high)
    rows: dict[str, list[dict]] = {"neuroroute": [], "heavy": [], "medium": []}
    started = time.time()
    for n, item in enumerate(items, 1):
        result = run_item(item)
        for name in rows:
            rows[name].append(result[name])
        print(f"{n}/{len(items)} {item['kind']:<9} nr={result['neuroroute']['correct']} heavy={result['heavy']['correct']}", flush=True)
        payload = {
            "models": {t: model_for(t) for t in ("small", "medium", "large", "verifier")},
            "seed": SEED,
            "elapsed_s": round(time.time() - started, 1),
            "summary": summarize(rows),
            "rows": rows,
        }
        OUT.write_text(json.dumps(payload, indent=2))
    print(json.dumps(payload["summary"]["vs_heavy"], indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

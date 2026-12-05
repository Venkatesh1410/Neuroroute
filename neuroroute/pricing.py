"""One price card for every comparison. Local calls are GPU-seconds, not free."""

from __future__ import annotations

import json
from functools import lru_cache
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
PRICE_PATH = ROOT / "configs" / "prices.json"


@lru_cache(maxsize=1)
def card() -> dict:
    return json.loads(PRICE_PATH.read_text())


def quote(kind: str, *, samples: int = 1) -> dict:
    """Return cost and reference latency for one node.

    ``samples`` is the number of generations billed. Agreement checks bill
    the extra draws; retrieval, code, and control stay at one.
    """
    spec = card()["nodes"][kind]
    repeats = max(1, samples) if kind in {"small", "medium", "large", "verifier"} else 1
    gpu_hour = float(card()["gpu_hour_usd"])
    if spec["hosted"]:
        pin = float(card()["large_prompt_usd_per_million"])
        pout = float(card()["large_completion_usd_per_million"])
        cost = repeats * (
            spec["prompt_tokens"] / 1_000_000 * pin
            + spec["completion_tokens"] / 1_000_000 * pout
        )
    else:
        cost = repeats * spec["gpu_seconds"] / 3600 * gpu_hour
    return {
        "kind": kind,
        "model": spec["model"],
        "family": spec["family"],
        "hosted": spec["hosted"],
        "cost_usd": cost,
        # Extra samples are billed, and issued together, so they add cost but not latency.
        "latency_ms": spec["latency_ms"],
        "prompt_tokens": spec["prompt_tokens"] * repeats,
        "completion_tokens": spec["completion_tokens"] * repeats,
        "samples": repeats,
    }


PATHS: dict[str, list[str]] = {
    "P1": ["solve:small"],
    "P2": ["solve:medium"],
    "P3": ["retrieve", "solve:small"],
    "P4": ["retrieve", "solve:medium"],
    "P5": ["solve:medium", "code"],
    "P6": ["solve:large"],
    "P7": ["retrieve", "solve:large"],
    "P8": ["retrieve", "solve:large", "verify"],
}

PATH_TITLES = {
    "P1": "Small model",
    "P2": "Medium model",
    "P3": "Retrieval, then small",
    "P4": "Retrieval, then medium",
    "P5": "Medium model and the code tool",
    "P6": "Large model",
    "P7": "Retrieval, then large",
    "P8": "Retrieval, large model, and a verifier",
}


def path_quote(path_id: str, modality: str) -> dict:
    cost = 0.0
    latency = 0.0
    nodes = []
    if modality == "image":
        nodes.append("vision")
    elif modality == "audio":
        nodes.append("asr")
    nodes.append("control")
    for step in PATHS[path_id]:
        if step.startswith("solve:"):
            nodes.append(step.split(":", 1)[1])
        elif step == "verify":
            nodes.append("verifier")
        else:
            nodes.append(step)
    for kind in nodes:
        samples = 3 if kind in {"small", "medium"} else 1
        part = quote(kind, samples=samples)
        cost += part["cost_usd"]
        latency += part["latency_ms"]
    return {"cost_usd": cost, "latency_ms": latency}

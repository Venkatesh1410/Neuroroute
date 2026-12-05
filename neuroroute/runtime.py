"""Load the fitted estimator, fuse, and thresholds. Training writes the file."""

from __future__ import annotations

import json
from pathlib import Path

from neuroroute.features import dot_predict, query_features, scale, signal_features

ROOT = Path(__file__).resolve().parent.parent
RUNTIME_PATH = ROOT / "data" / "runtime.json"
STUDY_PATH = ROOT / "data" / "study.json"

_MODEL: dict | None = None


def install(model: dict) -> None:
    global _MODEL
    _MODEL = model


def load() -> dict:
    global _MODEL
    if _MODEL is None:
        if not RUNTIME_PATH.exists():
            raise FileNotFoundError(
                "data/runtime.json is missing. Run python -m neuroroute.build first."
            )
        _MODEL = json.loads(RUNTIME_PATH.read_text())
    return _MODEL


def reset() -> None:
    global _MODEL
    _MODEL = None


def path_probability(path_id: str, text: str, risk: str, modality: str) -> float:
    model = load()
    vec = scale(query_features(text, risk, modality), model["query_mu"], model["query_sd"])
    spec = model["paths"][path_id]
    return dot_predict(vec, spec["coef"], spec["intercept"])


def fuse(signals: dict) -> tuple[float, float]:
    model = load()
    vec = scale(signal_features(signals), model["fuse_mu"], model["fuse_sd"])
    raw = dot_predict(vec, model["fusion"]["coef"], model["fusion"]["intercept"])
    table = model["isotonic"]
    index = max(0, min(len(table) - 1, int(round(raw * (len(table) - 1)))))
    return float(table[index]), float(raw)


def lambdas() -> tuple[float, float]:
    model = load()
    return float(model["lambda_cost"]), float(model["lambda_latency"])


def threshold(risk: str) -> float:
    return float(load()["thresholds"][risk])


def lift(name: str) -> float:
    return float(load()["lifts"].get(name, 0.0))

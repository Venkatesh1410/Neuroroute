"""Fit the estimator on the train cut, the thresholds on the calibration cut, and score the test cut once.

Nothing in here reads the test labels until the model, the lambdas, and the thresholds are already frozen.
"""

from __future__ import annotations

import json
import math
from collections import defaultdict

import numpy as np
from sklearn.isotonic import IsotonicRegression
from sklearn.linear_model import LogisticRegression

from neuroroute.features import dot_predict, query_features, scale, signal_features
from neuroroute.grade import grade, is_abstain, numbers_in
from neuroroute.items import COUNTS, generate
from neuroroute.loop import run_cascade, run_fixed_path, run_query, run_rules
from neuroroute.ocr import render_plaque
from neuroroute.pricing import PATHS as PATH_IDS
from neuroroute import runtime

SEED = 20261205


def _kwargs(item: dict) -> dict:
    extra = {}
    if item["modality"] == "image" and item["image_lines"]:
        extra["image"] = render_plaque(item["image_lines"])
    if item["modality"] == "audio" and item["transcript"]:
        extra["rehearsal_transcript"] = item["transcript"]
    return extra


def _fit_binary(x: np.ndarray, y: np.ndarray) -> tuple[list[float], float]:
    if y.min() == y.max():
        p = float(np.clip(y.mean(), 1e-4, 1 - 1e-4))
        return [0.0] * x.shape[1], math.log(p / (1 - p))
    clf = LogisticRegression(max_iter=600, C=0.2, random_state=0)
    clf.fit(x, y)
    return clf.coef_.ravel().tolist(), float(clf.intercept_[0])


def _standardize(x: np.ndarray) -> tuple[np.ndarray, list[float], list[float]]:
    mu = x.mean(axis=0)
    sd = x.std(axis=0)
    sd[sd < 1e-6] = 1.0
    return (x - mu) / sd, mu.tolist(), sd.tolist()


def _signals(row: dict, estimator_p: float) -> dict:
    return {
        "agreement": row["agreement"],
        "logprob": row["logprob"],
        "estimator_p": estimator_p,
        "relevance": row["relevance"],
        "retrieved": 1.0 if row["retrieved"] else 0.0,
        "tool_accepted": 1.0 if row["tool_accepted"] else 0.0,
        "tool_conflict": 1.0 if row["tool_conflict"] else 0.0,
        "verifier": row["verifier"],
        "verifier_ran": 0.0 if row["verifier"] is None else 1.0,
        "digit_count": float(len(numbers_in(row["question"]))),
        "tier": row["tier"],
        "risk": row["risk"],
        "abstain_phrase": 1.0 if row["abstain_phrase"] else 0.0,
        "answer_len": row["answer_len"],
    }


def _mean_diff(ids: list[str], by_id: dict, left: str, right: str) -> float:
    if not ids:
        return 0.0
    vals = [by_id[i][left]["correct"] - by_id[i][right]["correct"] for i in ids]
    return float(np.mean(vals))


def build_matrix(items: list[dict]) -> list[dict]:
    rows = []
    for index, item in enumerate(items):
        if index % 100 == 0:
            print(f"  matrix {index}/{len(items)}", flush=True)
        extra = _kwargs(item)
        for path_id in PATH_IDS:
            snap = run_fixed_path(item["query"], path_id, **extra)
            snap["id"] = item["id"]
            snap["split"] = item["split"]
            snap["kind"] = item["kind"]
            snap["correct"] = bool(grade(item, snap["answer"], False))
            rows.append(snap)
    return rows


def _identity_table() -> list[float]:
    return [i / 100 for i in range(101)]


def fit(items: list[dict], matrix: list[dict]) -> dict:
    by_item = {item["id"]: item for item in items}
    train_items = [item for item in items if item["split"] == "train"]
    train_ids = [item["id"] for item in train_items]
    by_id: dict[str, dict[str, dict]] = defaultdict(dict)
    for row in matrix:
        by_id[row["id"]][row["path"]] = row

    # Path estimator: query features only, train rows only.
    raw_rows = []
    for item in train_items:
        raw_rows.append(query_features(
            # The matrix question already includes perception text.
            by_id[item["id"]]["P1"]["question"],
            by_id[item["id"]]["P1"]["risk"],
            by_id[item["id"]]["P1"]["modality"],
        ))
    x_query = np.asarray(raw_rows, dtype=float)
    x_query, query_mu, query_sd = _standardize(x_query)
    paths = {}
    for path_id in PATH_IDS:
        y = np.asarray([1.0 if by_id[item["id"]][path_id]["correct"] else 0.0 for item in train_items])
        coef, intercept = _fit_binary(x_query, y)
        paths[path_id] = {"coef": coef, "intercept": intercept}

    def prior(item_id: str, path_id: str) -> float:
        row = by_id[item_id][path_id]
        vec = scale(query_features(row["question"], row["risk"], row["modality"]), query_mu, query_sd)
        return dot_predict(vec, paths[path_id]["coef"], paths[path_id]["intercept"])

    fuse_x = []
    fuse_y = []
    raw_pred = []
    for item in train_items:
        for path_id in PATH_IDS:
            row = by_id[item["id"]][path_id]
            fuse_x.append(signal_features(_signals(row, prior(item["id"], path_id))))
            fuse_y.append(1.0 if row["correct"] else 0.0)
    x_fuse = np.asarray(fuse_x, dtype=float)
    y_fuse = np.asarray(fuse_y, dtype=float)
    x_fuse_s, fuse_mu, fuse_sd = _standardize(x_fuse)
    coef, intercept = _fit_binary(x_fuse_s, y_fuse)
    for vec in x_fuse_s:
        raw_pred.append(dot_predict(vec.tolist(), coef, intercept))
    iso = IsotonicRegression(out_of_bounds="clip", y_min=0.0, y_max=1.0)
    iso.fit(np.asarray(raw_pred), y_fuse)
    table = [float(iso.predict([i / 100.0])[0]) for i in range(101)]

    disagree = [
        i for i in train_ids
        if by_id[i]["P1"]["number_disagree"] or by_id[i]["P2"]["number_disagree"]
    ]
    reason = [
        i for i in train_ids
        if by_id[i]["P1"]["reason_disagree"] or by_id[i]["P2"]["reason_disagree"]
    ]
    low_rel = [i for i in train_ids if by_id[i]["P4"]["relevance"] < 0.34]
    high = [i for i in train_ids if by_id[i]["P1"]["risk"] == "high"]
    lifts = {
        "code_disagree": float(np.clip(_mean_diff(disagree, by_id, "P5", "P2"), 0, 0.9)),
        "code_default": float(np.clip(_mean_diff(train_ids, by_id, "P5", "P2"), 0, 0.9)),
        "upgrade_disagree": float(np.clip(_mean_diff(reason or train_ids, by_id, "P6", "P2"), 0, 0.9)),
        "upgrade_default": float(np.clip(_mean_diff(train_ids, by_id, "P6", "P2"), 0, 0.9)),
        "retrieve_low": float(np.clip(_mean_diff(low_rel or train_ids, by_id, "P4", "P1"), 0, 0.9)),
        "retrieve_default": float(np.clip(_mean_diff(train_ids, by_id, "P4", "P2"), 0, 0.9)),
        "verify": float(np.clip(max(0.05, _mean_diff(high, by_id, "P8", "P7")), 0, 0.9)),
        "resend": float(np.clip(max(0.15, _mean_diff(high, by_id, "P8", "P1") * 0.5), 0, 0.9)),
    }
    model = {
        "seed": SEED,
        "query_mu": query_mu,
        "query_sd": query_sd,
        "fuse_mu": fuse_mu,
        "fuse_sd": fuse_sd,
        "paths": paths,
        "fusion": {"coef": coef, "intercept": intercept},
        "isotonic": table,
        "lifts": lifts,
        "lambda_cost": 16.0,
        "lambda_latency": 0.00004,
        "thresholds": {"low": 0.45, "medium": 0.5, "high": 0.55},
        "counts": COUNTS,
    }
    # Silence unused import if a future edit drops it. by_item documents the join.
    del by_item
    runtime.install(model)
    return model


def _router_rows(items: list[dict]) -> list[dict]:
    rows = []
    for item in items:
        result = run_query(item["query"], **_kwargs(item))
        correct = bool(grade(item, result["answer"], result["abstained"]))
        rows.append({
            "id": item["id"],
            "kind": item["kind"],
            "risk": result["risk"],
            "correct": correct,
            "abstained": bool(result["abstained"] or is_abstain(result["answer"])),
            "cost": result["cost_usd"],
            "latency": result["latency_ms"],
            "wall_ms": result["wall_ms"],
            "confidence": result["confidence"],
            "escalated": bool(result["escalated"]),
            "path": result["steps"][-1]["action"] if result["steps"] else "",
        })
    return rows


def _fixed_rows(items: list[dict], path_id: str) -> list[dict]:
    rows = []
    for item in items:
        snap = run_fixed_path(item["query"], path_id, **_kwargs(item))
        abstained = bool(is_abstain(snap["answer"]))
        rows.append({
            "id": item["id"],
            "kind": item["kind"],
            "correct": bool(grade(item, snap["answer"], abstained)),
            "abstained": abstained,
            "cost": snap["cost"],
            "latency": snap["latency"],
            "confidence": None,
            "escalated": False,
        })
    return rows


def _rule_rows(items: list[dict]) -> list[dict]:
    rows = []
    for item in items:
        snap = run_rules(item["query"], **_kwargs(item))
        abstained = bool(is_abstain(snap["answer"]))
        rows.append({
            "id": item["id"],
            "kind": item["kind"],
            "correct": bool(grade(item, snap["answer"], abstained)),
            "abstained": abstained,
            "cost": snap["cost"],
            "latency": snap["latency"],
            "confidence": None,
            "escalated": False,
            "path": snap["path"],
        })
    return rows


def _cascade_rows(items: list[dict]) -> list[dict]:
    rows = []
    for item in items:
        snap = run_cascade(item["query"], **_kwargs(item))
        abstained = bool(is_abstain(snap["answer"]))
        rows.append({
            "id": item["id"],
            "kind": item["kind"],
            "correct": bool(grade(item, snap["answer"], abstained)),
            "abstained": abstained,
            "cost": snap["cost"],
            "latency": snap["latency"],
            "confidence": None,
            "escalated": len(snap.get("tried") or []) > 1,
        })
    return rows


def _accuracy(rows: list[dict]) -> float:
    return float(np.mean([float(row["correct"]) for row in rows])) if rows else 0.0


def _cost(rows: list[dict]) -> float:
    return float(np.mean([row["cost"] for row in rows])) if rows else 0.0


def select_lambdas(cal_items: list[dict], model: dict) -> None:
    heavy = _fixed_rows(cal_items, "P8")
    heavy_acc = _accuracy(heavy)
    heavy_cost = _cost(heavy)
    best = None
    for lam_c in (8.0, 16.0, 32.0, 64.0):
        for lam_t in (0.0, 0.00003, 0.00008):
            model["lambda_cost"] = lam_c
            model["lambda_latency"] = lam_t
            runtime.install(model)
            rows = _router_rows(cal_items)
            acc = _accuracy(rows)
            cost = _cost(rows)
            feasible = acc >= heavy_acc - 0.03 and cost <= heavy_cost * 0.5
            # Prefer meeting the rehearsal goals, then higher accuracy, then lower cost.
            key = (1 if feasible else 0, acc, -cost)
            if best is None or key > best[0]:
                best = (key, lam_c, lam_t, acc, cost)
            print(f"  lambda c={lam_c:g} t={lam_t:g} acc={acc:.3f} cost={cost:.5f} feasible={feasible}", flush=True)
    _, lam_c, lam_t, acc, cost = best
    model["lambda_cost"] = lam_c
    model["lambda_latency"] = lam_t
    runtime.install(model)
    print(f"  chose lambda cost={lam_c:g} latency={lam_t:g} (cal acc {acc:.3f}, cost {cost:.5f})", flush=True)


def select_thresholds(cal_items: list[dict], model: dict) -> None:
    targets = {"low": 0.08, "medium": 0.07, "high": 0.04}
    by_risk = {
        "low": [item for item in cal_items if item["risk_gold"] == "low"],
        "medium": [item for item in cal_items if item["risk_gold"] == "medium"],
        "high": [item for item in cal_items if item["risk_gold"] == "high"],
    }
    # risk_gold is only used to slice the calibration cut. The router never receives it.
    for risk, pool in by_risk.items():
        if not pool:
            continue
        chosen = model["thresholds"][risk]
        best = None
        for step in range(8, 19):
            threshold = step / 20
            model["thresholds"][risk] = threshold
            runtime.install(model)
            rows = _router_rows(pool)
            acc = _accuracy(rows)
            accepted = [row for row in rows if not row["abstained"]]
            coverage = len(accepted) / len(rows)
            selective = (
                1 - float(np.mean([row["correct"] for row in accepted])) if accepted else 1.0
            )
            meets = selective <= targets[risk] and coverage >= 0.4
            key = (1 if meets else 0, acc, -selective, threshold)
            if best is None or key > best[0]:
                best = (key, threshold, acc, selective, coverage)
        _, threshold, acc, selective, coverage = best
        model["thresholds"][risk] = threshold
        runtime.install(model)
        print(
            f"  threshold {risk}={threshold:.2f} acc={acc:.3f} "
            f"selective_error={selective:.3f} coverage={coverage:.2f}",
            flush=True,
        )
        del chosen


def _ece(rows: list[dict]) -> float | None:
    scored = [row for row in rows if row.get("confidence") is not None]
    if not scored:
        return None
    conf = np.asarray([row["confidence"] for row in scored])
    correct = np.asarray([1.0 if row["correct"] else 0.0 for row in scored])
    edges = np.linspace(0, 1, 11)
    total = 0.0
    for i in range(10):
        if i < 9:
            mask = (conf >= edges[i]) & (conf < edges[i + 1])
        else:
            mask = (conf >= edges[i]) & (conf <= edges[i + 1])
        if not mask.any():
            continue
        total += float(mask.mean()) * abs(float(correct[mask].mean()) - float(conf[mask].mean()))
    return float(total)


def _summarize(rows: list[dict]) -> dict:
    correct = np.asarray([float(row["correct"]) for row in rows])
    cost = np.asarray([row["cost"] for row in rows], dtype=float)
    latency = np.asarray([row["latency"] for row in rows], dtype=float)
    n_correct = float(correct.sum())
    wrong = [
        (1.0 - float(row["abstained"])) * (1.0 - float(row["correct"]))
        for row in rows
    ]
    return {
        "accuracy": float(correct.mean()),
        "cost": float(cost.mean()),
        "latency_ms": float(np.median(latency)),
        "latency_p95_ms": float(np.percentile(latency, 95)),
        "cost_per_correct": float(cost.sum() / n_correct) if n_correct else None,
        "abstain": float(np.mean([float(row["abstained"]) for row in rows])),
        "wrong_accept": float(np.mean(wrong)),
        "escalation": float(np.mean([float(row.get("escalated") or 0.0) for row in rows])),
        "ece": _ece(rows),
        "n": len(rows),
    }


def _bootstrap(a: list[dict], b: list[dict]) -> dict:
    left = np.asarray([float(row["correct"]) for row in a])
    right = np.asarray([float(row["correct"]) for row in b])
    rng = np.random.default_rng(SEED)
    diffs = []
    idx = np.arange(len(left))
    for _ in range(1000):
        draw = rng.choice(idx, size=len(idx), replace=True)
        diffs.append(float(left[draw].mean() - right[draw].mean()))
    return {
        "diff": float(left.mean() - right.mean()),
        "lo": float(np.percentile(diffs, 2.5)),
        "hi": float(np.percentile(diffs, 97.5)),
    }


def _random_rows(items: list[dict], matrix: list[dict], cap: float) -> list[dict]:
    by_id: dict[str, dict[str, dict]] = defaultdict(dict)
    for row in matrix:
        by_id[row["id"]][row["path"]] = row
    rows = []
    for item in items:
        opts = [path for path in PATH_IDS if by_id[item["id"]][path]["cost"] <= cap]
        if not opts:
            opts = [min(PATH_IDS, key=lambda path: by_id[item["id"]][path]["cost"])]
        chosen = [by_id[item["id"]][path] for path in opts]
        # Expected correctness and cost of a uniform draw under the cap.
        rows.append({
            "id": item["id"],
            "kind": item["kind"],
            "correct": float(np.mean([1.0 if row["correct"] else 0.0 for row in chosen])),
            "abstained": float(np.mean([1.0 if is_abstain(row["answer"]) else 0.0 for row in chosen])),
            "cost": float(np.mean([row["cost"] for row in chosen])),
            "latency": float(np.mean([row["latency"] for row in chosen])),
            "confidence": None,
            "escalated": False,
        })
    return rows


def _cost_cap(cal_items: list[dict], matrix: list[dict], target: float) -> float:
    by_id: dict[str, dict[str, dict]] = defaultdict(dict)
    for row in matrix:
        if row["split"] != "cal":
            continue
        by_id[row["id"]][row["path"]] = row
    costs = [
        by_id[item["id"]][path]["cost"]
        for item in cal_items
        for path in PATH_IDS
    ]
    lo, hi = 0.0, max(costs)

    def mean_cost(cap: float) -> float:
        total = 0.0
        for item in cal_items:
            opts = [by_id[item["id"]][path]["cost"] for path in PATH_IDS if by_id[item["id"]][path]["cost"] <= cap]
            if not opts:
                opts = [min(by_id[item["id"]][path]["cost"] for path in PATH_IDS)]
            total += float(np.mean(opts))
        return total / len(cal_items)

    for _ in range(28):
        mid = (lo + hi) / 2
        if mean_cost(mid) < target:
            lo = mid
        else:
            hi = mid
    return hi


def _oracle_rows(items: list[dict], matrix: list[dict]) -> list[dict]:
    by_id: dict[str, dict[str, dict]] = defaultdict(dict)
    for row in matrix:
        by_id[row["id"]][row["path"]] = row
    rows = []
    for item in items:
        correct = [by_id[item["id"]][path] for path in PATH_IDS if by_id[item["id"]][path]["correct"]]
        if correct:
            best = min(correct, key=lambda row: row["cost"])
            rows.append({
                "id": item["id"], "kind": item["kind"], "correct": True,
                "abstained": bool(is_abstain(best["answer"])),
                "cost": best["cost"], "latency": best["latency"],
                "confidence": None, "escalated": False,
            })
        else:
            # No template path was right. Abstaining still costs the estimator.
            from neuroroute.pricing import quote
            overhead = quote("control")["cost_usd"]
            rows.append({
                "id": item["id"], "kind": item["kind"], "correct": bool(item["unanswerable"]),
                "abstained": True, "cost": overhead, "latency": quote("control")["latency_ms"],
                "confidence": None, "escalated": False,
            })
    return rows


def _best_train_path(matrix: list[dict]) -> str:
    scores = []
    for path_id in PATH_IDS:
        rows = [row for row in matrix if row["split"] == "train" and row["path"] == path_id]
        acc = float(np.mean([row["correct"] for row in rows]))
        cost = float(np.mean([row["cost"] for row in rows]))
        scores.append((acc, -cost, path_id))
    scores.sort(reverse=True)
    return scores[0][2]


def _curve(rows: list[dict]) -> list[dict]:
    scored = [row for row in rows if row.get("confidence") is not None]
    if not scored:
        return []
    order = sorted(scored, key=lambda row: row["confidence"], reverse=True)
    points = []
    step = max(1, len(order) // 20)
    for k in range(step, len(order) + 1, step):
        chunk = order[:k]
        acc = float(np.mean([float(row["correct"]) for row in chunk]))
        points.append({"coverage": k / len(order), "accuracy": acc, "risk": 1 - acc})
    return points


def _by_kind(rows: list[dict]) -> dict:
    out = {}
    for kind in ("factual", "math", "multihop", "tool", "image", "audio"):
        chunk = [row for row in rows if row["kind"] == kind]
        if chunk:
            out[kind] = {"accuracy": _accuracy(chunk), "cost": _cost(chunk), "n": len(chunk)}
    return out


def main() -> None:
    print("generating 1400 questions", flush=True)
    items = generate(SEED)
    print("running the 8 paths", flush=True)
    matrix = build_matrix(items)
    print("fitting", flush=True)
    model = fit(items, matrix)
    cal = [item for item in items if item["split"] == "cal"]
    test = [item for item in items if item["split"] == "test"]
    print("selecting lambdas on the calibration cut", flush=True)
    select_lambdas(cal, model)
    print("selecting thresholds on the calibration cut", flush=True)
    select_thresholds(cal, model)
    runtime.install(model)
    runtime.RUNTIME_PATH.write_text(json.dumps(model))
    runtime.reset()
    runtime.load()

    print("scoring the test cut", flush=True)
    methods_rows = {
        "neuroroute": _router_rows(test),
        "heavy": _fixed_rows(test, "P8"),
        "always_small": _fixed_rows(test, "P1"),
        "always_medium": _fixed_rows(test, "P2"),
        "always_large": _fixed_rows(test, "P6"),
        "rules": _rule_rows(test),
        "cascade": _cascade_rows(test),
    }
    cal_router = _router_rows(cal)
    cap = _cost_cap(cal, matrix, _cost(cal_router))
    test_matrix = [row for row in matrix if row["split"] == "test"]
    methods_rows["random"] = _random_rows(test, test_matrix, cap)
    methods_rows["oracle"] = _oracle_rows(test, test_matrix)
    best_path = _best_train_path(matrix)
    methods_rows["best_train_path"] = _fixed_rows(test, best_path)

    labels = {
        "neuroroute": "NeuroRoute",
        "heavy": "Fixed heavy pipeline",
        "always_small": "Always small",
        "always_medium": "Always medium",
        "always_large": "Always large",
        "rules": "Hand-written rules",
        "cascade": "Cascade, no planner",
        "random": "Random under the cost cap",
        "oracle": "Oracle, cheapest correct path",
        "best_train_path": f"Best train path ({best_path})",
    }
    summaries = []
    heavy_summary = _summarize(methods_rows["heavy"])
    nr = methods_rows["neuroroute"]
    for key, rows in methods_rows.items():
        summary = _summarize(rows)
        summary["id"] = key
        summary["label"] = labels[key]
        summary["cost_vs_heavy"] = summary["cost"] / heavy_summary["cost"] if heavy_summary["cost"] else None
        summary["latency_vs_heavy"] = (
            summary["latency_ms"] / heavy_summary["latency_ms"] if heavy_summary["latency_ms"] else None
        )
        summaries.append(summary)
    by_id = {row["id"]: row for row in summaries}
    vs_heavy = _bootstrap(nr, methods_rows["heavy"])
    vs_random = _bootstrap(nr, methods_rows["random"])
    study = {
        "seed": SEED,
        "n": {split: sum(COUNTS[split].values()) for split in COUNTS},
        "backend": "sim",
        "note": (
            "Rehearsal on simulated tiers with a fixed capability gap, priced from configs/prices.json. "
            "Reference latency is the price-card sum, not a live GPU. "
            "The test cut was not used to fit the estimator, the lambdas, or the thresholds."
        ),
        "lambda_cost": model["lambda_cost"],
        "lambda_latency": model["lambda_latency"],
        "thresholds": model["thresholds"],
        "lifts": model["lifts"],
        "best_train_path": best_path,
        "random_cost_cap": cap,
        "methods": summaries,
        "vs_heavy": vs_heavy,
        "vs_random": vs_random,
        "by_kind": {
            "neuroroute": _by_kind(nr),
            "heavy": _by_kind(methods_rows["heavy"]),
        },
        "risk_coverage": _curve(nr),
        "targets": {
            "accuracy_drop_vs_heavy": heavy_summary["accuracy"] - by_id["neuroroute"]["accuracy"],
            "cost_fraction_of_heavy": by_id["neuroroute"]["cost_vs_heavy"],
            "latency_fraction_of_heavy": by_id["neuroroute"]["latency_vs_heavy"],
            "ece": by_id["neuroroute"]["ece"],
            "random_diff_lo": vs_random["lo"],
        },
    }
    runtime.STUDY_PATH.parent.mkdir(exist_ok=True)
    runtime.STUDY_PATH.write_text(json.dumps(study, indent=2))
    print(json.dumps(study["targets"], indent=2))
    for row in summaries:
        print(
            f"{row['label']:28} acc={row['accuracy']:.3f} cost={row['cost']:.5f} "
            f"lat={row['latency_ms']:.0f} ece={row['ece']}"
        )


if __name__ == "__main__":
    main()

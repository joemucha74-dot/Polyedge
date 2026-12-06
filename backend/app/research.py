"""Deterministic research calculations; no trading or execution side effects."""
from math import exp, log, sqrt

def _clamp(p: float, eps: float = 1e-6) -> float:
    return max(eps, min(1-eps, float(p)))

def bayesian_update(prior: float, evidence: list[dict]) -> float:
    """Reliability-tempered likelihood-ratio update in log-odds space."""
    log_odds = log(_clamp(prior) / (1-_clamp(prior)))
    for item in evidence:
        lr = float(item["lr"]); reliability = float(item.get("reliability", 1))
        if lr <= 0 or not 0 <= reliability <= 1: raise ValueError("Invalid likelihood ratio or reliability")
        signed_log_lr = log(lr) if item.get("direction", "positive") == "positive" else -log(lr)
        log_odds += signed_log_lr * reliability
    return _clamp(1 / (1 + exp(-max(-30, min(30, log_odds)))))

def ensemble_summary(components: list[dict]) -> dict:
    if not components: raise ValueError("At least one component is required")
    total = sum(float(x["weight"]) for x in components)
    if total <= 0: raise ValueError("Component weights must sum to a positive value")
    p = sum(float(x["probability"]) * float(x["weight"]) for x in components) / total
    dispersion = sqrt(sum(float(x["weight"]) * (float(x["probability"])-p)**2 for x in components) / total)
    return {"probability": _clamp(p), "dispersion": dispersion}

def score_predictions(rows: list[dict]) -> dict:
    """Scores only resolved records; caller is responsible for temporal cohorting."""
    resolved = [r for r in rows if r.get("outcome") in (0, 1)]
    if not resolved: return {"n": 0, "brier": None, "log_loss": None, "accuracy": None}
    eps = 1e-9
    brier = sum((r["probability"]-r["outcome"])**2 for r in resolved)/len(resolved)
    loss = sum(-(r["outcome"]*log(max(eps,r["probability"])) + (1-r["outcome"])*log(max(eps,1-r["probability"]))) for r in resolved)/len(resolved)
    accuracy = sum((r["probability"] >= .5) == (r["outcome"] == 1) for r in resolved)/len(resolved)
    return {"n":len(resolved), "brier":brier, "log_loss":loss, "accuracy":accuracy}


def _logit(p: float) -> float:
    p = _clamp(p, 1e-6)
    return log(p / (1 - p))


def _sigmoid(x: float) -> float:
    return 1 / (1 + exp(-max(-30, min(30, x))))


def fit_platt_calibrator(rows: list[dict], iterations: int = 500) -> dict:
    """Fit logistic probability calibration using training rows only.

    The input feature is logit(raw_probability). L2 regularization keeps
    small/near-separable cohorts from producing extreme parameters.
    """
    if len(rows) < 2:
        raise ValueError("At least two training rows are required")
    xs = [_logit(float(r["probability"])) for r in rows]
    ys = [int(r["outcome"]) for r in rows]
    if any(y not in (0, 1) for y in ys):
        raise ValueError("Training outcomes must be binary")
    if len(set(ys)) < 2:
        raise ValueError("Calibration training requires both outcome classes")
    # Initialize intercept at observed training base rate; slope at identity.
    base = max(1e-4, min(1 - 1e-4, sum(ys) / len(ys)))
    a, b = log(base / (1 - base)), 1.0
    rate, ridge = 0.025, 0.02
    n = len(rows)
    for _ in range(iterations):
        ga = gb = 0.0
        for x, y in zip(xs, ys):
            err = _sigmoid(a + b * x) - y
            ga += err
            gb += err * x
        ga = ga / n
        gb = gb / n + ridge * (b - 1.0)
        a -= rate * ga
        b -= rate * gb
        a = max(-8.0, min(8.0, a))
        b = max(-5.0, min(5.0, b))
    return {"intercept": a, "slope": b, "training_n": n, "method": "platt-logistic-on-logit-probability", "ridge": ridge}


def apply_platt(probability: float, calibrator: dict) -> float:
    return _clamp(_sigmoid(float(calibrator["intercept"]) + float(calibrator["slope"]) * _logit(float(probability))))


def calibration_error(rows: list[dict], bins: int = 10) -> float | None:
    if not rows:
        return None
    total = 0.0
    for i in range(bins):
        group = [r for r in rows if min(bins - 1, int(_clamp(float(r["probability"])) * bins)) == i]
        if group:
            avg_p = sum(float(r["probability"]) for r in group) / len(group)
            avg_y = sum(int(r["outcome"]) for r in group) / len(group)
            total += len(group) / len(rows) * abs(avg_p - avg_y)
    return total


def walk_forward_evaluation(rows: list[dict], min_train: int = 20, test_limit: int = 500) -> dict:
    """Prequential evaluation: calibrate each forecast only on earlier records
    whose outcomes were already resolved at that forecast's creation time.
    """
    ordered = sorted(rows, key=lambda r: (r["created_at"], r["id"]))
    tested, skipped = [], 0
    for current in ordered:
        if current.get("outcome") not in (0, 1):
            continue
        current_time = current["created_at"]
        train = [r for r in ordered if r["created_at"] < current_time
                 and r.get("outcome") in (0, 1)
                 and r.get("resolved_at") is not None
                 and r["resolved_at"] <= current_time]
        if len(train) < min_train or len({r["outcome"] for r in train}) < 2:
            skipped += 1
            continue
        raw = float(current["ensemble"])
        calibrator = fit_platt_calibrator([{"probability": r["ensemble"], "outcome": r["outcome"]} for r in train])
        calibrated = apply_platt(raw, calibrator)
        tested.append({"id": current["id"], "created_at": current_time.isoformat(),
                       "outcome": current["outcome"], "raw_probability": raw,
                       "calibrated_probability": calibrated, "training_n": len(train),
                       "components": current.get("components") or [], "calibrator": calibrator})
        if len(tested) >= test_limit:
            break
    if not tested:
        return {"status": "insufficient_history", "min_train": min_train, "available_resolved": sum(r.get("outcome") in (0, 1) for r in ordered),
                "evaluated_n": 0, "skipped_n": skipped, "raw": score_predictions([]), "calibrated": score_predictions([]),
                "raw_ece": None, "calibrated_ece": None, "records": []}
    raw_rows = [{"probability": x["raw_probability"], "outcome": x["outcome"]} for x in tested]
    cal_rows = [{"probability": x["calibrated_probability"], "outcome": x["outcome"]} for x in tested]
    by_model = {}
    for row in tested:
        for component in row["components"]:
            model_id = str(component.get("id") or component.get("name") or "unknown")
            probability = component.get("probability")
            if probability is None:
                continue
            by_model.setdefault(model_id, []).append({"probability": float(probability), "outcome": row["outcome"]})
    component_comparison = [{"model_id": model_id, **score_predictions(model_rows)}
                           for model_id, model_rows in sorted(by_model.items())]
    component_comparison.sort(key=lambda x: (x["brier"] if x["brier"] is not None else 1, x["model_id"]))
    return {"status": "ok", "method": "expanding-window-prequential-platt-calibration",
            "leakage_policy": "For each test forecast, training records must have an earlier forecast timestamp and an outcome resolved no later than the test forecast timestamp.",
            "min_train": min_train, "evaluated_n": len(tested), "skipped_n": skipped,
            "raw": score_predictions(raw_rows), "calibrated": score_predictions(cal_rows),
            "raw_ece": calibration_error(raw_rows), "calibrated_ece": calibration_error(cal_rows),
            "component_comparison": component_comparison, "records": tested}


def adaptive_ensemble_policy(rows: list[dict], min_model_n: int = 10, window: int = 100,
                             degradation_delta: float = 0.04) -> dict:
    """Build a conservative model-weight policy from resolved historical forecasts.

    Only outcomes resolved by `as_of` are eligible. A model is disabled when it
    lacks enough observations or its recent rolling Brier score materially
    degrades versus the preceding window. Weights are inverse-Brier with a
    floor and a 50% shrinkage toward equal weights to avoid brittle selection.
    """
    from collections import defaultdict
    from datetime import datetime, timezone
    now = datetime.now(timezone.utc)
    def utc(value):
        if value is None: return None
        return value.replace(tzinfo=timezone.utc) if value.tzinfo is None else value.astimezone(timezone.utc)
    eligible = [r for r in rows if r.get("outcome") in (0, 1)
                and r.get("resolved_at") is not None and utc(r["resolved_at"]) <= now]
    eligible.sort(key=lambda r: (r["created_at"], r["id"]))
    scores = defaultdict(list)
    for row in eligible:
        for component in row.get("components") or []:
            mid = str(component.get("id") or component.get("name") or "unknown")
            p = component.get("probability")
            if p is None:
                continue
            p = _clamp(float(p))
            scores[mid].append({"probability": p, "outcome": int(row["outcome"]),
                                "created_at": row["created_at"]})
    models = []
    for mid, observations in sorted(scores.items()):
        observations.sort(key=lambda x: x["created_at"])
        n = len(observations)
        recent = observations[-window:]
        previous = observations[-2*window:-window] if n > window else []
        current_brier = score_predictions(recent)["brier"] if recent else None
        previous_brier = score_predictions(previous)["brier"] if previous else None
        enough = n >= min_model_n
        degraded = bool(enough and len(previous) >= max(5, min_model_n // 2)
                        and current_brier is not None and previous_brier is not None
                        and current_brier > previous_brier + degradation_delta)
        active = enough and not degraded
        models.append({"model_id": mid, "n": n, "brier": current_brier,
                       "previous_brier": previous_brier, "recent_n": len(recent),
                       "previous_n": len(previous), "degraded": degraded,
                       "active": active, "reason": ("insufficient_sample" if not enough else
                       "rolling_brier_degradation" if degraded else "eligible")})
    active_models = [m for m in models if m["active"] and m["brier"] is not None]
    if active_models:
        raw = {m["model_id"]: 1.0 / max(0.02, float(m["brier"])) for m in active_models}
        total = sum(raw.values())
        inverse = {k: v/total for k, v in raw.items()}
        equal = 1.0 / len(active_models)
        weights = {k: 0.5*inverse[k] + 0.5*equal for k in inverse}
    else:
        weights = {}
    for model in models:
        model["suggested_weight"] = round(weights.get(model["model_id"], 0.0), 6)
    # Regime labels are descriptive diagnostics from available recorded price histories.
    regime_counts = defaultdict(int)
    for row in eligible:
        snap = row.get("input_snapshot") or {}
        history = [float(x) for x in (snap.get("history") or []) if isinstance(x, (int, float)) and 0 < x < 1]
        if len(history) < 4:
            regime = "insufficient_history"
        else:
            returns = [history[i]/history[i-1]-1 for i in range(1, len(history)) if history[i-1] > 0]
            vol = (sum((x - sum(returns)/len(returns))**2 for x in returns)/max(1, len(returns)-1))**0.5 if returns else 0
            drift = history[-1] - history[0]
            regime = "high_volatility" if vol >= 0.08 else "trending_up" if drift >= 0.08 else "trending_down" if drift <= -0.08 else "range_bound"
        regime_counts[regime] += 1
    return {"status": "ok" if active_models else "insufficient_history",
            "as_of": now.isoformat(), "resolved_n": len(eligible), "min_model_n": min_model_n,
            "window": window, "degradation_delta": degradation_delta,
            "models": models, "weights": weights,
            "regimes": dict(regime_counts),
            "policy": "rolling-inverse-brier-shrunk-50pct-to-equal",
            "safety": "Weights are research recommendations only; disabled models are excluded. Insufficient history never triggers automatic model activation. This policy is not yet wired to live execution."}

"""Native Stage 16C all-market forecast generation.

This is a transparent, price-history-derived baseline, not a trained model or
an independent estimate of event truth. It deliberately has no news/LLM
claims and no external evidence unless a future version supplies provenance.
"""
from __future__ import annotations
from math import log1p, sqrt
from typing import Any

MODEL_SPECS = [
    ("market-anchor@1.0.0", "Market anchor", 0.30),
    ("momentum-drift@1.0.0", "Momentum drift", 0.25),
    ("mean-reversion@1.0.0", "Mean reversion", 0.20),
    ("activity-adjusted@1.0.0", "Activity-adjusted", 0.25),
]

def _clamp(value: float, low: float = 0.001, high: float = 0.999) -> float:
    return max(low, min(high, float(value)))

def build_market_forecast(*, market_id: str, question: str, category: str,
                          midpoint: float, history: list[float], volume: float,
                          liquidity: float, adaptive_weights: dict[str, float] | None = None,
                          min_history: int = 5, model_validation_ready: bool = False,
                          validation_details: dict[str, Any] | None = None) -> dict[str, Any]:
    """Replicate the Stage 12 four-component baseline on server-collected data."""
    prior = _clamp(midpoint)
    hist = [_clamp(x) for x in history if 0 < float(x) < 1]
    tail = hist[-8:]
    changes = [tail[i] - tail[i-1] for i in range(1, len(tail))]
    momentum = sum(changes) / len(changes) if changes else 0.0
    mean = sum(hist[-12:]) / len(hist[-12:]) if hist else prior
    activity = min(1.0, log1p(max(0.0, volume) + max(0.0, liquidity)) / log1p(1_000_000))
    raw = [
        (prior, "Anchored to the current CLOB midpoint."),
        (_clamp(prior + max(-0.08, min(0.08, momentum * 0.55))),
         f"Recent {len(changes)} price changes; mean move {momentum:.6f} per observation."),
        (_clamp(prior + (mean - prior) * 0.30),
         f"Rolling history mean {mean:.6f}; shrunk 30% toward that mean."),
        (_clamp(prior + momentum * (0.15 + 0.35 * activity)),
         f"Momentum scaled by activity proxy {activity:.4f} from volume and liquidity."),
    ]
    weights = {mid: base for mid, _, base in MODEL_SPECS}
    if adaptive_weights:
        proposed = {mid: max(0.0, float(adaptive_weights.get(mid, 0.0))) for mid, _, _ in MODEL_SPECS}
        total = sum(proposed.values())
        # Only use a complete policy that explicitly allocates positive weight.
        if total > 0:
            weights = {key: value / total for key, value in proposed.items()}
    components = []
    for (model_id_, name, _), (probability, reason) in zip(MODEL_SPECS, raw):
        components.append({"id": model_id_, "name": name, "probability": probability,
                           "weight": weights[model_id_], "reason": reason})
    ensemble = _clamp(sum(x["probability"] * x["weight"] for x in components))
    dispersion = sqrt(sum(x["weight"] * (x["probability"] - ensemble) ** 2 for x in components))
    history_ready = len(hist) >= min_history
    quality = "ready" if history_ready else "warming_up"
    execution_eligible = bool(history_ready and model_validation_ready)
    execution_block_reason = None if execution_eligible else (
        "insufficient_market_history" if not history_ready else "model_validation_insufficient")
    return {
        "market_id": str(market_id), "question": question, "category": category,
        "prior": prior, "posterior": prior, "ensemble": ensemble,
        "dispersion": dispersion, "components": components, "evidence": [],
        "model_version_ids": [x[0] for x in MODEL_SPECS],
        "features": {"history_count": len(hist), "momentum": momentum, "rolling_mean": mean,
                     "activity_proxy": activity, "volume": max(0.0, volume),
                     "liquidity": max(0.0, liquidity)},
        "quality_status": quality,
        "execution_eligible": execution_eligible,
        "execution_block_reason": execution_block_reason,
        "model_validation_ready": bool(model_validation_ready),
        "validation_details": validation_details or {"status": "insufficient_resolved_outcomes"},
        "limitations": [
            "Research baseline derived from market price history; not an independently trained event-probability model.",
            "No independently sourced news or event evidence was available; Bayesian posterior equals the market prior.",
            "Price-history observations are not resolved event outcomes and do not establish predictive skill.",
        ],
    }

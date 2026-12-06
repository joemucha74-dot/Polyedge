import pytest
from app.research import bayesian_update, ensemble_summary, score_predictions

def test_neutral_evidence_preserves_prior():
    assert bayesian_update(.4, []) == pytest.approx(.4)

def test_positive_evidence_increases_probability():
    assert bayesian_update(.4, [{"lr":2,"reliability":1,"direction":"positive"}]) > .4

def test_negative_evidence_decreases_probability():
    assert bayesian_update(.4, [{"lr":2,"reliability":1,"direction":"negative"}]) < .4

def test_reliability_tempers_evidence():
    full=bayesian_update(.4,[{"lr":3,"reliability":1,"direction":"positive"}])
    half=bayesian_update(.4,[{"lr":3,"reliability":.5,"direction":"positive"}])
    assert .4 < half < full

def test_weighted_ensemble_and_dispersion():
    result=ensemble_summary([{"probability":.2,"weight":1},{"probability":.6,"weight":1}])
    assert result["probability"] == pytest.approx(.4)
    assert result["dispersion"] == pytest.approx(.2)

def test_metrics_only_use_resolved_records():
    result=score_predictions([{"probability":.8,"outcome":1},{"probability":.3,"outcome":None}])
    assert result["n"] == 1 and result["brier"] == pytest.approx(.04)

from datetime import datetime, timedelta, timezone
from app.research import fit_platt_calibrator, apply_platt, walk_forward_evaluation

def test_platt_calibrator_returns_bounded_probability():
    rows = [{"probability": .8, "outcome": 1}, {"probability": .7, "outcome": 1},
            {"probability": .2, "outcome": 0}, {"probability": .3, "outcome": 0}]
    model = fit_platt_calibrator(rows)
    p = apply_platt(.75, model)
    assert 0 < p < 1

def test_walk_forward_uses_only_resolved_prior_records():
    base = datetime(2025, 1, 1, tzinfo=timezone.utc)
    rows = []
    for i in range(12):
        created = base + timedelta(days=i)
        rows.append({"id": str(i), "created_at": created, "resolved_at": created + timedelta(hours=1),
                     "ensemble": .8 if i % 2 else .2, "outcome": 1 if i % 2 else 0})
    result = walk_forward_evaluation(rows, min_train=10)
    assert result["status"] == "ok"
    assert result["evaluated_n"] == 2
    assert all(r["training_n"] >= 10 for r in result["records"])

def test_walk_forward_skips_records_without_available_training_labels():
    base = datetime(2025, 1, 1, tzinfo=timezone.utc)
    rows = [{"id": str(i), "created_at": base + timedelta(days=i),
             "resolved_at": base + timedelta(days=i+30), "ensemble": .5, "outcome": i % 2}
            for i in range(12)]
    result = walk_forward_evaluation(rows, min_train=10)
    assert result["status"] == "insufficient_history"
    assert result["evaluated_n"] == 0

def test_walk_forward_requires_both_classes_in_available_training():
    base = datetime(2025, 1, 1, tzinfo=timezone.utc)
    rows = [{"id": str(i), "created_at": base + timedelta(days=i),
             "resolved_at": base + timedelta(days=i, hours=1), "ensemble": .7, "outcome": 1}
            for i in range(12)]
    result = walk_forward_evaluation(rows, min_train=10)
    assert result["status"] == "insufficient_history"
    assert result["evaluated_n"] == 0

from app.research import adaptive_ensemble_policy

def test_adaptive_policy_weights_eligible_models_and_normalizes():
    base = datetime.now(timezone.utc) - timedelta(days=40)
    rows = []
    for i in range(24):
        outcome = i % 2
        rows.append({"id": str(i), "created_at": base + timedelta(days=i),
                     "resolved_at": base + timedelta(days=i, hours=1), "outcome": outcome,
                     "components": [
                         {"id": "strong", "probability": .9 if outcome else .1},
                         {"id": "weak", "probability": .55},
                     ], "input_snapshot": {"history": [.2, .25, .3, .35]}})
    result = adaptive_ensemble_policy(rows, min_model_n=10, window=10)
    assert result["status"] == "ok"
    assert abs(sum(result["weights"].values()) - 1) < 1e-8
    assert result["weights"]["strong"] > result["weights"]["weak"]
    assert result["resolved_n"] == 24

def test_adaptive_policy_disables_insufficient_models():
    base = datetime.now(timezone.utc) - timedelta(days=3)
    rows = [{"id": str(i), "created_at": base + timedelta(hours=i),
             "resolved_at": base + timedelta(hours=i, minutes=1), "outcome": i % 2,
             "components": [{"id": "new-model", "probability": .6}], "input_snapshot": {}}
            for i in range(4)]
    result = adaptive_ensemble_policy(rows, min_model_n=10, window=10)
    assert result["status"] == "insufficient_history"
    assert result["models"][0]["active"] is False
    assert result["models"][0]["reason"] == "insufficient_sample"

def test_adaptive_policy_ignores_unresolved_future_outcomes():
    future = datetime.now(timezone.utc) + timedelta(days=2)
    row = {"id": "future", "created_at": datetime.now(timezone.utc),
           "resolved_at": future, "outcome": 1,
           "components": [{"id": "future-model", "probability": .99}], "input_snapshot": {}}
    result = adaptive_ensemble_policy([row], min_model_n=5)
    assert result["resolved_n"] == 0
    assert result["models"] == []

def test_adaptive_policy_flags_recent_model_degradation():
    base = datetime.now(timezone.utc) - timedelta(days=30)
    rows = []
    for i in range(20):
        outcome = i % 2
        # First window is accurate; second window is confidently wrong.
        p = (.9 if outcome else .1) if i < 10 else (.1 if outcome else .9)
        rows.append({"id": str(i), "created_at": base + timedelta(days=i),
                     "resolved_at": base + timedelta(days=i, hours=1), "outcome": outcome,
                     "components": [{"id": "degrading", "probability": p}], "input_snapshot": {}})
    result = adaptive_ensemble_policy(rows, min_model_n=10, window=10, degradation_delta=.04)
    model = result["models"][0]
    assert model["degraded"] is True
    assert model["active"] is False
    assert model["suggested_weight"] == 0

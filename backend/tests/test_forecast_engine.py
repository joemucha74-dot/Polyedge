from app.forecast_engine import build_market_forecast, MODEL_SPECS


def test_autonomous_forecast_replicates_four_component_baseline():
    result = build_market_forecast(market_id="m1", question="Will event occur?", category="sports",
        midpoint=0.55, history=[0.50, 0.51, 0.52, 0.53, 0.54], volume=1000, liquidity=500,
        model_validation_ready=True, validation_details={"status": "validated"})
    assert result["prior"] == 0.55
    assert result["posterior"] == result["prior"]  # no independent evidence supplied
    assert len(result["components"]) == 4
    assert [x["id"] for x in result["components"]] == [x[0] for x in MODEL_SPECS]
    assert abs(sum(x["weight"] for x in result["components"]) - 1.0) < 1e-9
    assert 0 < result["ensemble"] < 1
    assert result["execution_eligible"] is True
    assert result["model_validation_ready"] is True


def test_forecast_warms_up_without_enough_price_history():
    result = build_market_forecast(market_id="m1", question="Will event occur?", category="other",
        midpoint=0.55, history=[0.50, 0.51], volume=0, liquidity=0, min_history=5)
    assert result["quality_status"] == "warming_up"
    assert result["execution_eligible"] is False
    assert result["execution_block_reason"] == "insufficient_market_history"


def test_adaptive_weights_only_use_supplied_positive_policy_weights():
    result = build_market_forecast(market_id="m1", question="Q", category="other", midpoint=0.5,
        history=[0.49, 0.50, 0.51, 0.52, 0.53], volume=10, liquidity=10,
        adaptive_weights={"market-anchor@1.0.0": 3, "momentum-drift@1.0.0": 1})
    weights = {x["id"]: x["weight"] for x in result["components"]}
    assert weights["market-anchor@1.0.0"] == 0.75
    assert weights["momentum-drift@1.0.0"] == 0.25
    assert weights["mean-reversion@1.0.0"] == 0
    assert weights["activity-adjusted@1.0.0"] == 0


def test_market_anchor_only_when_history_flat_and_no_evidence():
    result = build_market_forecast(market_id="m1", question="Q", category="other", midpoint=0.42,
        history=[0.42] * 6, volume=100, liquidity=100)
    assert abs(result["ensemble"] - 0.42) < 1e-9
    assert result["dispersion"] < 1e-9
    assert result["evidence"] == []
    assert len(result["limitations"]) == 3


def test_sufficient_price_history_is_not_enough_without_resolved_model_validation():
    result = build_market_forecast(market_id="m1", question="Q", category="other", midpoint=0.51,
        history=[0.48, 0.49, 0.50, 0.51, 0.52], volume=100, liquidity=100,
        model_validation_ready=False)
    assert result["quality_status"] == "ready"
    assert result["execution_eligible"] is False
    assert result["execution_block_reason"] == "model_validation_insufficient"


def test_validated_model_and_sufficient_market_history_allow_risk_review():
    result = build_market_forecast(market_id="m1", question="Q", category="other", midpoint=0.51,
        history=[0.48, 0.49, 0.50, 0.51, 0.52], volume=100, liquidity=100,
        model_validation_ready=True)
    assert result["execution_eligible"] is True

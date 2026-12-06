import pytest
from app.institutional_intelligence import predictive_update, portfolio_risk, optimize_allocations, execution_gate


def test_bayesian_update_uses_provenance_and_deduplicates_sources():
    result = predictive_update(.5, "Will the team win the match?", "sports", [
        {"source_id":"a1","source_group":"wire-a","likelihood_ratio":2,"reliability":1,"freshness":1,"provenance":"official report"},
        {"source_id":"a2","source_group":"wire-a","likelihood_ratio":4,"reliability":.5,"freshness":1,"provenance":"duplicate syndication"},
        {"source_id":"b1","source_group":"wire-b","likelihood_ratio":.5,"reliability":1,"freshness":1,"provenance":"independent report"},
    ])
    assert result["event_type"] == "sports"
    assert result["evidence_used"] == 2
    assert result["conflict_status"] == "conflicted"
    assert 0 < result["posterior"] < 1
    assert result["evidence_rejected"][0]["reason"] == "duplicate_source_group_lower_weight"


def test_bayesian_update_rejects_missing_source_identity():
    result = predictive_update(.4, "generic event", "general", [{"likelihood_ratio":2,"reliability":1}])
    assert result["evidence_used"] == 0
    assert result["posterior"] == pytest.approx(.4)


def test_portfolio_risk_reports_worst_case_and_concentration():
    result = portfolio_risk([
        {"market_id":"m1","risk_group":"team","model_probability":.6,"market_price":.5,"notional_usd":100},
        {"market_id":"m2","risk_group":"team","model_probability":.55,"market_price":.5,"notional_usd":50},
    ], 1000)
    assert result["gross_notional_usd"] == 150
    assert result["worst_case_loss_usd"] == 150
    assert result["largest_group_bankroll_share"] == pytest.approx(.15)
    assert result["risk_groups"][0]["market_count"] == 2


def test_optimizer_applies_edge_liquidity_and_portfolio_caps():
    result = optimize_allocations([
        {"market_id":"m1","model_probability":.7,"market_price":.5,"liquidity_usd":10000},
        {"market_id":"m2","model_probability":.51,"market_price":.5,"liquidity_usd":10000},
    ], 10000)
    assert result["total_allocation_usd"] <= 1000
    assert result["allocations"][0]["allocation_usd"] <= 200
    assert result["allocations"][1]["allocation_usd"] == 0
    assert result["execution_authorized"] is False


def test_execution_gate_fails_closed_and_never_submits_order():
    result = execution_gate(live_trading_enabled=False, auto_execution_enabled=False,
        operator_armed=True, kill_switch_active=False, validation_ready=True,
        worker_healthy=True, explicit_order_approval=True, market_liquid=True, credentials_ready=True)
    assert result["status"] == "blocked"
    assert "live_trading_enabled" in result["blockers"]
    assert result["order_submitted"] is False


def test_portfolio_rejects_nonpositive_bankroll():
    with pytest.raises(ValueError):
        portfolio_risk([], 0)

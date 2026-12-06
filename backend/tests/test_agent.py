from app.agent import TradeProposal, evaluate_proposal, classify_market

POLICY = {
    "daily_loss_limit": 25.0, "max_drawdown_pct": 5.0, "max_order_usd": 5.0,
    "max_open_exposure_usd": 20.0, "max_open_positions": 4, "min_edge": 0.06,
    "max_spread": 0.05, "max_data_age_seconds": 30,
}
STATE = {"halted": False, "armed": True, "daily_loss_usd": 0.0, "drawdown_pct": 0.0,
         "open_exposure_usd": 0.0, "open_positions": 0, "data_feed_healthy": True,
         "account_reconciled": True}

def proposal(**changes):
    base = dict(market_id="m1", token_id="t1", category="sports", side="BUY", probability=0.72,
                limit_price=0.60, size_usd=5.0, spread=0.02, liquidity_usd=100.0,
                data_age_seconds=2.0, fee_rate=0.01, slippage_estimate=0.01)
    base.update(changes)
    return TradeProposal(**base)

def test_risk_supervisor_approves_eligible_proposal():
    result = evaluate_proposal(proposal(), POLICY, STATE)
    assert result["approved"] is True
    assert result["reasons"] == []
    assert abs(result["net_edge"] - 0.10) < 1e-9

def test_halted_or_unarmed_agent_cannot_trade():
    state = {**STATE, "halted": True}
    result = evaluate_proposal(proposal(), POLICY, state)
    assert result["approved"] is False
    assert "risk_supervisor_halted" in result["reasons"]

def test_daily_loss_drawdown_and_stale_data_block_trade():
    state = {**STATE, "daily_loss_usd": 25.0, "drawdown_pct": 6.0, "data_feed_healthy": False}
    result = evaluate_proposal(proposal(data_age_seconds=99), POLICY, state)
    assert result["approved"] is False
    assert {"daily_loss_limit_reached", "maximum_drawdown_reached", "stale_market_data"}.issubset(set(result["reasons"]))

def test_exposure_and_market_quality_limits_block_trade():
    state = {**STATE, "open_exposure_usd": 18.0, "open_positions": 4}
    result = evaluate_proposal(proposal(size_usd=5.0, spread=0.08, liquidity_usd=10.0), POLICY, state)
    assert result["approved"] is False
    assert "maximum_open_positions_reached" in result["reasons"]
    assert "maximum_open_exposure_exceeded" in result["reasons"]
    assert "spread_too_wide" in result["reasons"]
    assert "insufficient_displayed_liquidity" in result["reasons"]

def test_sports_and_non_sports_market_classification():
    assert classify_market({"tags": [{"label": "NBA"}]}, {}) == "sports"
    assert classify_market({"tags": [{"label": "Politics"}]}, {}) == "other"

def test_non_finite_input_fails_closed():
    result = evaluate_proposal(proposal(spread=float("nan")), POLICY, STATE)
    assert result["approved"] is False
    assert "non_finite_market_or_order_input" in result["reasons"]


def test_net_edge_accounts_for_fees_and_slippage():
    p = proposal(fee_rate=0.02, slippage_estimate=0.03)
    assert abs(p.net_edge - 0.07) < 1e-9

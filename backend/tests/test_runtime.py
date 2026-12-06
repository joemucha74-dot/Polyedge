from app.agent_runtime import fractional_kelly_size, _find_number

def test_fractional_kelly_is_capped_by_policy_and_remaining_exposure():
    size = fractional_kelly_size(0.80, 0.50, 1000, 5, 3, 0.05, 0.10)
    assert 0 < size <= 3

def test_uncertainty_reduces_fractional_kelly_size():
    low = fractional_kelly_size(0.75, 0.50, 100, 100, 100, 0.01, 0.10)
    high = fractional_kelly_size(0.75, 0.50, 100, 100, 100, 0.30, 0.10)
    assert high < low

def test_invalid_probability_never_sizes_a_trade():
    assert fractional_kelly_size(1.0, 0.5, 100, 5, 5, 0.1) == 0

def test_daily_pnl_parser_uses_latest_series_point():
    assert _find_number({"data": [{"t": 1, "p": -2.0}, {"t": 2, "p": -3.5}]}, {"pnl", "p"}) == -3.5


def test_authenticated_account_adapter_converts_six_decimal_collateral():
    from app.execution import PolymarketExecutionAdapter
    adapter = object.__new__(PolymarketExecutionAdapter)
    class FakeClient:
        def list_positions(self, **kwargs): return []
        def list_open_orders(self): return []
        def list_account_trades(self): return []
        def get_portfolio_value(self): return {"value": 0}
        def get_balance_allowance(self, **kwargs): return {"balance": "12500000"}
    adapter.client = FakeClient()
    result = adapter.reconcile_account()
    assert result["cash_usd"] == 12.5
    assert result["equity_usd"] == 12.5

def test_account_adapter_fails_closed_when_balance_method_is_missing():
    import pytest
    from app.execution import PolymarketExecutionAdapter, LiveExecutionUnavailable
    adapter = object.__new__(PolymarketExecutionAdapter)
    class IncompleteClient:
        def list_positions(self, **kwargs): return []
        def list_open_orders(self): return []
        def list_account_trades(self): return []
        def get_portfolio_value(self): return {"value": 0}
    adapter.client = IncompleteClient()
    with pytest.raises(LiveExecutionUnavailable):
        adapter.reconcile_account()


def test_stage16c_persists_native_forecast_and_respects_refresh_cooldown():
    from datetime import datetime, timezone, timedelta
    from uuid import uuid4
    from sqlalchemy import select, desc
    from app.database import Base, engine, SessionLocal
    from app.models import Market, MarketSnapshot, Prediction
    from app.agent_runtime import _generate_autonomous_forecasts

    Base.metadata.create_all(bind=engine)
    market_id = f"stage16c-{uuid4().hex}"
    now = datetime.now(timezone.utc)
    with SessionLocal() as db:
        db.add(Market(id=market_id, question="Will the test event occur?", yes_token_id="yes-token"))
        for i, price in enumerate([0.48, 0.49, 0.50, 0.51]):
            db.add(MarketSnapshot(market_id=market_id, observed_at=now-timedelta(minutes=20-i*5),
                yes_price=price, no_price=1-price, volume=100, liquidity=500, source="test"))
        db.commit()
        markets = [{"market_id": market_id, "volume_24h": 100, "liquidity": 500}]
        books = {market_id: {"available": True, "midpoint": 0.52, "best_bid": 0.51,
            "best_ask": 0.53, "spread": 0.02, "depth_imbalance": 0.1,
            "observed_at": now.isoformat()}}
        generated = _generate_autonomous_forecasts(db, markets, books, {market_id: "sports"})
        assert generated == 1
        prediction = db.scalar(select(Prediction).where(Prediction.market_id == market_id)
                                .order_by(desc(Prediction.created_at)).limit(1))
        assert prediction is not None
        assert prediction.input_snapshot["source"] == "stage16c_autonomous"
        assert prediction.input_snapshot["history_count"] == 5
        assert prediction.input_snapshot["execution_eligible"] is False
        assert prediction.input_snapshot["execution_block_reason"] == "model_validation_insufficient"
        assert len(prediction.components) == 4
        # A second scan inside the refresh interval must not create another record.
        assert _generate_autonomous_forecasts(db, markets, books, {market_id: "sports"}) == 0


def test_live_forecast_validation_requires_prior_comparison_cohort():
    from datetime import datetime, timezone, timedelta
    from uuid import uuid4
    from sqlalchemy import create_engine, select
    from sqlalchemy.orm import Session
    from app.database import Base
    from app.models import Market, Prediction, VerifiedPredictionOutcome, VerifiedSettlement
    from app.agent_runtime import _adaptive_forecast_weights

    test_engine = create_engine("sqlite:///:memory:")
    Base.metadata.create_all(test_engine)
    model_ids = ["market-anchor@1.0.0", "momentum-drift@1.0.0",
                 "mean-reversion@1.0.0", "activity-adjusted@1.0.0"]
    market_id = f"validation-{uuid4().hex}"
    with Session(test_engine) as db:
        db.add(Market(id=market_id, question="Validation test"))
        now = datetime.now(timezone.utc)
        for i in range(30):
            components = [{"id": mid, "probability": 0.8, "weight": 0.25} for mid in model_ids]
            pid = f"v30-{i}-{uuid4().hex[:6]}"
            db.add(Prediction(id=pid, market_id=market_id,
                question="Validation test", created_at=now-timedelta(days=45-i),
                prior=0.8, posterior=0.8, ensemble=0.8, dispersion=0.0,
                input_snapshot={}, components=components, evidence=[], model_version_ids=model_ids,
                outcome=1, resolved_at=now-timedelta(days=44-i), content_hash=uuid4().hex*2))
            # Operator-entered Prediction.outcome is not a trusted training label.
            pass
        db.commit()
        _weights, ready, details = _adaptive_forecast_weights(db)
        assert ready is False
        assert details["resolved_observations"] == 0
        assert details["models"] == []
        db.add(VerifiedSettlement(market_id=market_id, outcome=1, authority="polymarket_gamma_api",
            source_url="https://gamma-api.polymarket.com/markets/test", resolved_at=now,
            verified_at=now, raw_payload_hash=uuid4().hex*2,
            verification_method="test", raw_status={"status": ["resolved"]}))
        for prediction in db.scalars(select(Prediction).where(Prediction.market_id == market_id)).all():
            db.add(VerifiedPredictionOutcome(prediction_id=prediction.id, market_id=market_id, outcome=1,
                settlement_verified_at=now, settlement_source="polymarket_gamma_api"))
        db.commit()
        _weights, ready, details = _adaptive_forecast_weights(db)
        assert ready is False
        assert details["resolved_observations"] == 30
        for i in range(15):
            components = [{"id": mid, "probability": 0.8, "weight": 0.25} for mid in model_ids]
            pid = f"v45-{i}-{uuid4().hex[:6]}"
            db.add(Prediction(id=pid, market_id=market_id,
                question="Validation test", created_at=now-timedelta(days=15-i),
                prior=0.8, posterior=0.8, ensemble=0.8, dispersion=0.0,
                input_snapshot={}, components=components, evidence=[], model_version_ids=model_ids,
                outcome=1, resolved_at=now-timedelta(days=14-i), content_hash=uuid4().hex*2))
            db.add(VerifiedPredictionOutcome(prediction_id=pid, market_id=market_id, outcome=1,
                settlement_verified_at=now, settlement_source="polymarket_gamma_api"))
        db.commit()
        weights, ready, details = _adaptive_forecast_weights(db)
        assert ready is True
        assert set(weights) == set(model_ids)
        assert all(x["previous_n"] >= 15 for x in details["models"])

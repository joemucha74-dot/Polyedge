from datetime import datetime, timezone
from app.event_intelligence import parse_gamma_resolution, verify_gamma_payload, _relevance


def test_gamma_resolution_requires_closed_and_explicit_resolved_status():
    payload = {"closed": True, "umaResolutionStatus": "resolved",
        "outcomes": '["No", "Yes"]', "outcomePrices": '["1", "0"]',
        "closedTime": "2026-12-05T12:00:00Z"}
    result = parse_gamma_resolution(payload)
    assert result is not None and result["outcome"] == 0
    payload["closed"] = False
    assert parse_gamma_resolution(payload) is None
    payload["closed"] = True
    payload["umaResolutionStatus"] = "proposed"
    assert parse_gamma_resolution(payload) is None


def test_gamma_resolution_rejects_non_binary_and_ambiguous_prices():
    base = {"closed": True, "resolutionStatus": "resolved",
        "outcomes": '["Yes", "No"]', "outcomePrices": '["0.7", "0.3"]'}
    assert parse_gamma_resolution(base) is None
    base["outcomes"] = '["A", "B", "C"]'
    base["outcomePrices"] = '["1", "0", "0"]'
    assert parse_gamma_resolution(base) is None
    base["outcomes"] = '["Yes", "No"]'
    base["outcomePrices"] = '["0", "1"]'
    base.pop("closedTime", None)
    assert parse_gamma_resolution(base) is None


def test_verified_payload_hashes_authoritative_raw_response():
    payload = {"id": "123", "closed": True, "umaResolutionStatus": "resolved",
        "outcomes": '["Yes", "No"]', "outcomePrices": '["0", "1"]',
        "closedTime": "2026-12-05T12:00:00Z"}
    verified = verify_gamma_payload("123", payload)
    assert verified["outcome"] == 0
    assert len(verified["raw_payload_hash"]) == 64
    assert verified["authority"] == "polymarket_gamma_api"
    assert verify_gamma_payload("different-id", payload) is None


def test_evidence_relevance_requires_multiple_shared_terms():
    assert _relevance("Will the Federal Reserve cut rates in June?", "Federal Reserve holds interest rates") > 0
    assert _relevance("Will candidate win election?", "Weather forecast for Tokyo") == 0


def test_persisting_verified_settlement_creates_separate_verified_prediction_label():
    from datetime import timedelta
    from uuid import uuid4
    from sqlalchemy import create_engine, select
    from sqlalchemy.orm import Session
    from app.database import Base
    from app.models import Market, Prediction, VerifiedPredictionOutcome, VerifiedSettlement
    from app.event_intelligence import persist_verified_settlement

    engine = create_engine("sqlite:///:memory:")
    Base.metadata.create_all(engine)
    now = datetime.now(timezone.utc)
    market_id = "settlement-test-" + uuid4().hex
    with Session(engine) as db:
        db.add(Market(id=market_id, question="Will test settle YES?"))
        prediction_id = "pred-" + uuid4().hex
        db.add(Prediction(id=prediction_id, market_id=market_id, question="Will test settle YES?",
            created_at=now-timedelta(days=1), prior=.5, posterior=.5, ensemble=.55,
            dispersion=.1, input_snapshot={}, components=[], evidence=[], model_version_ids=[],
            outcome=0, resolved_at=now, content_hash=uuid4().hex*2))
        post_resolution_id = "post-resolution-" + uuid4().hex
        db.add(Prediction(id=post_resolution_id, market_id=market_id, question="Will test settle YES?",
            created_at=now+timedelta(minutes=1), prior=.99, posterior=.99, ensemble=.99,
            dispersion=.01, input_snapshot={}, components=[], evidence=[], model_version_ids=[],
            outcome=None, resolved_at=None, content_hash=uuid4().hex*2))
        db.commit()
        verified = {"market_id": market_id, "outcome": 1, "authority": "polymarket_gamma_api",
            "source_url": "https://gamma-api.polymarket.com/markets/1", "resolved_at": now,
            "raw_payload_hash": uuid4().hex*2, "verification_method": "strict-test",
            "status": ["resolved"], "outcomes": ["yes", "no"], "prices": [1, 0]}
        assert persist_verified_settlement(db, verified) is True
        label = db.get(VerifiedPredictionOutcome, prediction_id)
        assert label is not None and label.outcome == 1
        assert db.get(VerifiedPredictionOutcome, post_resolution_id) is None
        assert db.get(Prediction, prediction_id).outcome == 0  # legacy manual label is not overwritten
        assert db.get(VerifiedSettlement, market_id).authority == "polymarket_gamma_api"
        assert persist_verified_settlement(db, verified) is False


def test_previously_unlinked_evidence_can_be_linked_after_market_discovery():
    from uuid import uuid4
    from sqlalchemy import create_engine, select
    from sqlalchemy.orm import Session
    from app.database import Base
    from app.models import EventEvidence, Market
    from app.event_intelligence import _store_evidence

    engine = create_engine("sqlite:///:memory:")
    Base.metadata.create_all(engine)
    with Session(engine) as db:
        _store_evidence(db, "rss:test", "Test Publisher", "https://example.org/item",
            "Federal Reserve interest rates update", "Central bank rate decision", "news_rss",
            .8, datetime.now(timezone.utc), {"id": "same"}, [])
        db.commit()
        record = db.scalar(select(EventEvidence))
        assert record.market_id is None
        market = Market(id="market-rates-"+uuid4().hex,
            question="Will the Federal Reserve change interest rates?")
        db.add(market); db.commit()
        inserted = _store_evidence(db, "rss:test", "Test Publisher", "https://example.org/item",
            "Federal Reserve interest rates update", "Central bank rate decision", "news_rss",
            .8, datetime.now(timezone.utc), {"id": "same"}, [market])
        db.commit()
        assert inserted is False
        assert record.market_id == market.id
        assert record.relevance_score >= .40


def test_stage16e_validation_deduplicates_markets_and_uses_chronological_holdout():
    from datetime import datetime, timezone, timedelta
    from app.quant_validation import build_validation_report
    start=datetime(2025,1,1,tzinfo=timezone.utc)
    rows=[]
    for i in range(160):
        y=int(i%2==0)
        p=.65 if y else .35
        rows.append({"market_id":f"m{i}","created_at":start+timedelta(days=i),
                     "outcome":y,"ensemble":p,"prior":.5})
    # duplicate market with a later forecast must not inflate the cohort
    rows.append({"market_id":"m0","created_at":start+timedelta(days=121),
                 "outcome":1,"ensemble":.99,"prior":.5})
    report=build_validation_report(rows)
    assert report["cohort_n"] == 160
    assert report["train_n"] == 112 and report["test_n"] == 48
    assert report["status"] == "evaluated"
    assert report["metrics"]["ensemble"]["brier"] < report["metrics"]["market_prior"]["brier"]
    assert report["calibration"] is not None
    assert report["governance"]["calibration_is_diagnostic_only"] is True


def test_stage16e_insufficient_cohort_fails_closed():
    from datetime import datetime, timezone
    from app.quant_validation import build_validation_report
    rows=[{"market_id":str(i),"created_at":datetime.now(timezone.utc),
           "outcome":i%2,"ensemble":.6,"prior":.5} for i in range(30)]
    report=build_validation_report(rows)
    assert report["status"] == "insufficient_sample"
    assert report["calibration"] is None

"""Persistent Stage 16B agent runtime.

The worker is a separate process from FastAPI and the browser. It continuously
reconciles the account, refreshes market intelligence, evaluates persisted
forecasts and submits only risk-approved orders when both live feature flags
and the operator arm state are active.
"""
from __future__ import annotations

import asyncio
import hashlib
import json
import logging
import os
import socket
import uuid
from datetime import datetime, timezone, timedelta
from typing import Any

from sqlalchemy import select, desc
from sqlalchemy.exc import IntegrityError
from sqlalchemy.orm import Session

from .config import settings
from .database import Base, engine, SessionLocal
from .models import (AgentControl, AgentEvent, AgentOrder, AgentWorkerState,
                     AgentEquitySnapshot, AgentSignal, EventEvidence, Market, MarketSnapshot, Prediction,
                     VerifiedPredictionOutcome, VerifiedSettlement, utcnow)
from .agent import TradeProposal, evaluate_proposal
from .market_intelligence import discover_markets, fetch_orderbook
from .forecast_engine import build_market_forecast
from .research import adaptive_ensemble_policy
from .execution import PolymarketExecutionAdapter, LiveExecutionUnavailable
from .event_intelligence import scan_and_verify_settlements, collect_external_evidence

log = logging.getLogger("polyedge.agent.worker")
WORKER_ID = f"{socket.gethostname()}:{uuid.uuid4().hex[:12]}"


def _worker_row(db: Session) -> AgentWorkerState:
    row = db.get(AgentWorkerState, "primary")
    if row is None:
        row = AgentWorkerState(id="primary", status="starting", worker_id=WORKER_ID)
        db.add(row); db.commit(); db.refresh(row)
    return row


def _control(db: Session) -> AgentControl:
    row = db.get(AgentControl, "primary")
    if row is None:
        row = AgentControl(id="primary", mode="live", armed=False, halted=True,
                           halt_reason="Worker initialized; live trading is not armed")
        db.add(row)
        try:
            db.commit(); db.refresh(row)
        except IntegrityError:
            db.rollback()
            row = db.get(AgentControl, "primary")
            if row is None: raise
    return row


def _event(db: Session, event_type: str, reason: str, payload: dict | None = None,
           severity: str = "info") -> None:
    db.add(AgentEvent(event_type=event_type, reason=reason,
                      payload=payload or {}, severity=severity))
    db.commit()


def _plain(value: Any) -> Any:
    if hasattr(value, "model_dump"):
        return value.model_dump(mode="json")
    if isinstance(value, dict):
        return value
    if isinstance(value, (list, tuple)):
        return [_plain(x) for x in value]
    if hasattr(value, "__dict__"):
        return {k: _plain(v) for k, v in vars(value).items() if not k.startswith("_")}
    return value


def _find_number(value: Any, names: set[str]) -> float | None:
    if isinstance(value, dict):
        for key, item in value.items():
            if key.lower() in names:
                try:
                    return float(item)
                except (TypeError, ValueError):
                    pass
        for item in value.values():
            found = _find_number(item, names)
            if found is not None:
                return found
    elif isinstance(value, list):
        for item in reversed(value):
            found = _find_number(item, names)
            if found is not None:
                return found
    return None


def fractional_kelly_size(probability: float, price: float, equity_usd: float,
                          max_order_usd: float, remaining_exposure_usd: float,
                          dispersion: float, fraction: float = 0.10) -> float:
    """Conservative binary-contract sizing, capped by policy and uncertainty."""
    if not (0 < probability < 1 and 0 < price < 1) or equity_usd <= 0:
        return 0.0
    raw_kelly = max(0.0, (probability - price) / max(1e-9, 1.0 - price))
    uncertainty_haircut = max(0.20, 1.0 - min(0.80, max(0.0, dispersion) * 2.0))
    stake = equity_usd * raw_kelly * max(0.0, min(fraction, 0.25)) * uncertainty_haircut
    return max(0.0, min(stake, max_order_usd, remaining_exposure_usd))


def _account_reconcile() -> dict[str, Any]:
    """Fetch account truth from authenticated SDK. Any missing source fails closed."""
    adapter = PolymarketExecutionAdapter()
    try:
        account = adapter.reconcile_account()
        client = adapter.client
        pnl_raw = _plain(client.get_user_pnl(interval="day"))
        daily_pnl = _find_number(pnl_raw, {"pnl", "net_pnl", "profit_loss", "profitandloss", "p"})
        if daily_pnl is None:
            raise LiveExecutionUnavailable("SDK daily P&L response did not contain a recognized P&L value")
        account["daily_pnl_usd"] = daily_pnl
        account["daily_loss_usd"] = max(0.0, -daily_pnl)
        return account
    finally:
        adapter.close()


def _update_equity_risk(db: Session, control: AgentControl, account: dict[str, Any]) -> None:
    now = utcnow()
    equity = float(account["equity_usd"])
    if equity <= 0:
        raise ValueError("Reconciled account equity must be positive")
    latest = db.scalar(select(AgentEquitySnapshot).order_by(desc(AgentEquitySnapshot.observed_at)).limit(1))
    high_water = max(equity, latest.equity_usd if latest else equity)
    # Preserve a running high-water mark by scanning the bounded recent snapshot history.
    historical_high = db.scalar(select(AgentEquitySnapshot.equity_usd).order_by(desc(AgentEquitySnapshot.equity_usd)).limit(1))
    high_water = max(high_water, float(historical_high or 0.0))
    drawdown = max(0.0, (high_water - equity) / high_water * 100.0) if high_water else 0.0
    db.add(AgentEquitySnapshot(observed_at=now, equity_usd=equity, source="polymarket-sdk-account-reconciliation"))
    control.daily_loss_usd = float(account["daily_loss_usd"])
    control.drawdown_pct = drawdown
    control.open_exposure_usd = float(account["open_exposure_usd"])
    control.open_positions = int(account["open_positions"])
    control.telemetry_valid = True
    if control.daily_loss_usd >= control.daily_loss_limit or drawdown >= control.max_drawdown_pct:
        control.armed = False
        control.halted = True
        control.halt_reason = "Daily loss limit reached" if control.daily_loss_usd >= control.daily_loss_limit else "Maximum observed-equity drawdown reached"
    db.commit()


def _sync_markets(db: Session, markets: list[dict]) -> int:
    synced = 0
    for item in markets:
        market_id = str(item.get("market_id") or "").strip()
        if not market_id:
            continue
        row = db.get(Market, market_id)
        if row is None:
            row = Market(id=market_id, question=str(item.get("question") or "Untitled market"),
                         condition_id=item.get("condition_id"), yes_token_id=item.get("yes_token_id"))
            db.add(row)
        else:
            row.question = str(item.get("question") or row.question)
            row.condition_id = item.get("condition_id") or row.condition_id
            row.yes_token_id = item.get("yes_token_id") or row.yes_token_id
            row.updated_at = utcnow()
        synced += 1
    db.commit()
    return synced


def _adaptive_forecast_weights(db: Session) -> tuple[dict[str, float] | None, bool, dict[str, Any]]:
    rows = db.execute(select(Prediction, VerifiedPredictionOutcome).join(
        VerifiedPredictionOutcome, VerifiedPredictionOutcome.prediction_id == Prediction.id).join(
        VerifiedSettlement, (VerifiedSettlement.market_id == Prediction.market_id) &
        (VerifiedSettlement.outcome == VerifiedPredictionOutcome.outcome))
        .order_by(desc(Prediction.created_at)).limit(5000)).all()
    policy_rows = [{"id": prediction.id, "created_at": prediction.created_at,
                    "resolved_at": verified.settlement_verified_at,
                    "outcome": verified.outcome, "components": prediction.components,
                    "input_snapshot": prediction.input_snapshot}
                   for prediction, verified in reversed(rows)]
    minimum = settings.agent_forecast_min_resolved_n
    policy = adaptive_ensemble_policy(policy_rows, min_model_n=minimum, window=30)
    models = policy.get("models", [])
    required_ids = {"market-anchor@1.0.0", "momentum-drift@1.0.0",
                    "mean-reversion@1.0.0", "activity-adjusted@1.0.0"}
    by_id = {x.get("model_id"): x for x in models}
    prior_window_minimum = max(5, minimum // 2)
    validated = bool(required_ids.issubset(by_id) and all(
        by_id[mid].get("active") and by_id[mid].get("previous_n", 0) >= prior_window_minimum
        for mid in required_ids))
    details = {"status": "validated" if validated else "insufficient_or_degraded",
               "resolved_observations": policy.get("resolved_n", 0),
               "minimum_per_component": minimum,
               "minimum_prior_comparison_cohort": prior_window_minimum,
               "models": [{"model_id": x.get("model_id"), "n": x.get("n"),
                           "previous_n": x.get("previous_n"), "brier": x.get("brier"),
                           "previous_brier": x.get("previous_brier"),
                           "active": x.get("active"), "degraded": x.get("degraded")}
                          for x in models]}
    weights = policy.get("weights") if validated else None
    return weights, validated, details


def _forecast_hash_payload(record: dict) -> str:
    canonical = {k: record[k] for k in ("id", "createdAt", "marketId", "question", "inputSnapshot",
                "prior", "posterior", "ensemble", "dispersion", "models", "evidence", "versions", "outcome")}
    return hashlib.sha256(json.dumps(canonical, sort_keys=True, separators=(",", ":"), ensure_ascii=False).encode()).hexdigest()


def _generate_autonomous_forecasts(db: Session, markets: list[dict], books_by_market: dict[str, dict],
                                   market_category: dict[str, str]) -> int:
    """Persist fresh Stage 12-compatible forecasts for discovered binary markets."""
    now = datetime.now(timezone.utc)
    pending_snapshots = []
    eligible_markets = []
    for item in markets:
        market_id = str(item.get("market_id") or "")
        market = db.get(Market, market_id) if market_id else None
        book = books_by_market.get(market_id)
        if not market or not market.yes_token_id or not book or not book.get("available"):
            continue
        midpoint = float(book.get("midpoint") or 0.0)
        if not 0 < midpoint < 1:
            continue
        latest_snapshot = db.scalar(select(MarketSnapshot).where(MarketSnapshot.market_id == market_id)
                                    .order_by(desc(MarketSnapshot.observed_at)).limit(1))
        latest_time = latest_snapshot.observed_at if latest_snapshot else None
        if latest_time and latest_time.tzinfo is None:
            latest_time = latest_time.replace(tzinfo=timezone.utc)
        if latest_time is None or (now - latest_time).total_seconds() >= settings.agent_snapshot_interval_seconds:
            pending_snapshots.append(MarketSnapshot(market_id=market_id, yes_price=midpoint,
                no_price=max(0.001, min(0.999, 1.0-midpoint)), volume=float(item.get("volume_24h") or 0.0),
                liquidity=float(item.get("liquidity") or 0.0), source="polymarket_clob_midpoint"))
        eligible_markets.append((item, market, book))
    if pending_snapshots:
        db.add_all(pending_snapshots)
        db.commit()

    adaptive_weights, model_validation_ready, validation_details = _adaptive_forecast_weights(db)
    generated = 0
    for item, market, book in eligible_markets:
        market_id = market.id
        latest_prediction = db.scalar(select(Prediction).where(Prediction.market_id == market_id)
                                      .order_by(desc(Prediction.created_at)).limit(1))
        if latest_prediction:
            created = latest_prediction.created_at
            if created.tzinfo is None:
                created = created.replace(tzinfo=timezone.utc)
            if (now - created).total_seconds() < settings.agent_forecast_refresh_seconds:
                continue
        snapshots = db.scalars(select(MarketSnapshot).where(MarketSnapshot.market_id == market_id)
                               .order_by(desc(MarketSnapshot.observed_at)).limit(12)).all()
        history = [float(x.yes_price) for x in reversed(snapshots)]
        volume = float(item.get("volume_24h") or 0.0)
        liquidity = float(item.get("liquidity") or 0.0)
        forecast = build_market_forecast(market_id=market_id, question=market.question,
            category=market_category.get(market_id, "other"), midpoint=float(book["midpoint"]),
            history=history, volume=volume, liquidity=liquidity,
            adaptive_weights=adaptive_weights, min_history=settings.agent_forecast_min_history,
            model_validation_ready=model_validation_ready, validation_details=validation_details)
        prediction_id = f"auto-{uuid.uuid4().hex}"
        created_at = now
        linked_evidence = db.scalars(select(EventEvidence).where(
            EventEvidence.market_id == market_id,
            EventEvidence.retrieved_at >= now - timedelta(days=7)).order_by(
            desc(EventEvidence.published_at), desc(EventEvidence.retrieved_at)).limit(12)).all()
        linked_evidence = [ev for ev in linked_evidence if ev.published_at is None or
            (ev.published_at.replace(tzinfo=timezone.utc) if ev.published_at.tzinfo is None else ev.published_at) >=
            now - timedelta(days=(120 if ev.evidence_type == "economic_observation" else 30))]
        evidence_payload = [{"source_id": ev.source_id, "publisher": ev.publisher,
            "source_url": ev.source_url, "title": ev.title, "summary": ev.summary,
            "evidence_type": ev.evidence_type, "credibility_score": ev.credibility_score,
            "published_at": ev.published_at.isoformat() if ev.published_at else None,
            "retrieved_at": ev.retrieved_at.isoformat(), "relevance_score": ev.relevance_score,
            "content_hash": ev.content_hash} for ev in linked_evidence]
        input_snapshot = {
            "yesPrice": forecast["prior"], "history": history, "volume": volume,
            "liquidity": liquidity, "category": forecast["category"],
            "source": "stage16c_autonomous", "forecast_engine": "polyedge-four-component-baseline@1.0.0",
            "forecast_quality": forecast["quality_status"],
            "execution_eligible": forecast["execution_eligible"],
            "execution_block_reason": forecast["execution_block_reason"],
            "model_validation_ready": forecast["model_validation_ready"],
            "validation_details": forecast["validation_details"],
            "history_count": forecast["features"]["history_count"],
            "momentum": forecast["features"]["momentum"],
            "rolling_mean": forecast["features"]["rolling_mean"],
            "activity_proxy": forecast["features"]["activity_proxy"],
            "stage16d_evidence_count": len(evidence_payload),
            "evidence_policy": "context_only_no_probability_adjustment_without_validated_event_specific_model",
            "market_data": {"midpoint": book["midpoint"], "best_bid": book["best_bid"],
                            "best_ask": book["best_ask"], "spread": book["spread"],
                            "depth_imbalance": book.get("depth_imbalance"),
                            "observed_at": book.get("observed_at")},
            "limitations": forecast["limitations"],
        }
        record = {"id": prediction_id, "createdAt": created_at.isoformat(), "marketId": market_id,
            "question": market.question, "inputSnapshot": input_snapshot,
            "prior": forecast["prior"], "posterior": forecast["posterior"],
            "ensemble": forecast["ensemble"], "dispersion": forecast["dispersion"],
            "models": forecast["components"], "evidence": evidence_payload,
            "versions": forecast["model_version_ids"], "outcome": None}
        digest = _forecast_hash_payload(record)
        row = Prediction(id=prediction_id, market_id=market_id, question=market.question,
            created_at=created_at, prior=forecast["prior"], posterior=forecast["posterior"],
            ensemble=forecast["ensemble"], dispersion=forecast["dispersion"],
            input_snapshot=input_snapshot, components=forecast["components"], evidence=evidence_payload,
            model_version_ids=forecast["model_version_ids"], outcome=None,
            client_fingerprint=hashlib.sha256(json.dumps(record, sort_keys=True, default=str).encode()).hexdigest(),
            content_hash=digest)
        db.add(row)
        try:
            db.commit()
            generated += 1
        except IntegrityError:
            db.rollback()
    if generated:
        _event(db, "autonomous_forecasts_generated", "Stage 16C generated fresh market forecasts",
               {"generated": generated, "market_universe": len(markets),
                "adaptive_weights_active": bool(adaptive_weights)}, "info")
    return generated


async def _fetch_books_for_markets(markets: list[dict]) -> dict[str, dict]:
    semaphore = asyncio.Semaphore(12)
    async def one(item):
        market_id = str(item.get("market_id") or "")
        token_id = item.get("yes_token_id")
        if not market_id or not token_id or not item.get("enable_order_book", True):
            return market_id, {"available": False, "reason": "no_clob_token_or_orderbook"}
        async with semaphore:
            try:
                return market_id, await fetch_orderbook(str(token_id))
            except Exception as exc:
                return market_id, {"available": False, "reason": type(exc).__name__}
    pairs = await asyncio.gather(*(one(item) for item in markets))
    return dict(pairs)


async def _scan_and_evaluate(db: Session, control: AgentControl, account: dict | None) -> tuple[int, int, int]:
    market_result = await discover_markets(limit=settings.agent_market_scan_limit, category="all")
    markets = market_result.get("markets", [])
    _sync_markets(db, markets)
    market_category = {str(m["market_id"]): m.get("category", "other") for m in markets if m.get("market_id")}
    books_by_market = await _fetch_books_for_markets(markets)
    generated_forecasts = _generate_autonomous_forecasts(db, markets, books_by_market, market_category)
    predictions = db.scalars(select(Prediction).order_by(desc(Prediction.created_at)).limit(500)).all()
    now = datetime.now(timezone.utc)
    candidates = []
    seen_market_forecasts: set[str] = set()
    for prediction in predictions:
        # Only the newest unresolved forecast per market can drive a new order.
        if prediction.market_id in seen_market_forecasts:
            continue
        seen_market_forecasts.add(prediction.market_id)
        if prediction.outcome is not None:
            continue
        snapshot = prediction.input_snapshot or {}
        if settings.agent_auto_execution_enabled and not (
            snapshot.get("source") == "stage16c_autonomous"
            and snapshot.get("model_validation_ready") is True
            and snapshot.get("execution_eligible") is True
        ):
            continue
        age = max(0.0, (now - prediction.created_at.replace(tzinfo=timezone.utc) if prediction.created_at.tzinfo is None else now - prediction.created_at).total_seconds())
        if age > settings.agent_max_forecast_age_seconds:
            continue
        market = db.get(Market, prediction.market_id)
        if not market or not market.yes_token_id:
            continue
        candidates.append((prediction, market, age))
    books = []
    for prediction, market, _age in candidates:
        snapshot = prediction.input_snapshot or {}
        if snapshot.get("source") == "stage16c_autonomous" and not snapshot.get("execution_eligible", False):
            books.append({"available": False, "reason": "forecast_history_warming_up"})
            continue
        cached = books_by_market.get(prediction.market_id)
        if cached is not None:
            books.append(cached)
        else:
            try:
                books.append(await fetch_orderbook(market.yes_token_id))
            except Exception as exc:
                books.append({"available": False, "reason": type(exc).__name__})
    attempted_book_checks = [item for item in books if not (isinstance(item, dict) and item.get("reason") == "forecast_history_warming_up")]
    book_failures = sum(1 for item in attempted_book_checks if not isinstance(item, dict) or not item.get("available"))
    if attempted_book_checks and book_failures == len(attempted_book_checks) and control.armed:
        control.armed = False; control.halted = True
        control.halt_reason = "All candidate order-book requests failed; market-data circuit breaker activated"
        db.commit()
        raise RuntimeError(control.halt_reason)
    evaluated = 0
    submitted = 0
    policy = {k: getattr(control, k) for k in ("daily_loss_limit", "max_drawdown_pct", "max_order_usd",
        "max_open_exposure_usd", "max_open_positions", "min_edge", "max_spread", "max_data_age_seconds")}
    state = {"halted": control.halted, "armed": control.armed, "daily_loss_usd": control.daily_loss_usd,
        "drawdown_pct": control.drawdown_pct, "open_exposure_usd": control.open_exposure_usd,
        "open_positions": control.open_positions, "data_feed_healthy": True,
        "account_reconciled": control.telemetry_valid}
    equity = float(account.get("equity_usd", 0.0)) if account else 0.0
    for (prediction, market, forecast_age), book in zip(candidates, books):
        if not isinstance(book, dict) or not book.get("available"):
            continue
        observed = datetime.fromisoformat(book["observed_at"].replace("Z", "+00:00"))
        data_age = max(0.0, (datetime.now(timezone.utc) - observed).total_seconds())
        price = float(book["best_ask"])
        spread = float(book["spread"])
        liquidity = float(book["ask_depth_usd"])
        probability = float(prediction.ensemble)
        remaining = max(0.0, control.max_open_exposure_usd - control.open_exposure_usd)
        cash_cap = min(control.max_order_usd, float(account.get("cash_usd", 0.0))) if account else 0.0
        size_usd = fractional_kelly_size(probability, price, equity, cash_cap,
            remaining, float(prediction.dispersion), settings.agent_fractional_kelly)
        proposal = TradeProposal(market_id=prediction.market_id, token_id=market.yes_token_id,
            category=market_category.get(prediction.market_id, "other"), side="BUY",
            probability=probability, limit_price=price, size_usd=size_usd, spread=spread,
            liquidity_usd=liquidity, data_age_seconds=data_age,
            fee_rate=settings.agent_fee_buffer, slippage_estimate=max(0.001, spread / 2.0))
        # One submitted order per forecast/token pair, even if the quote moves on later cycles.
        client_order_id = hashlib.sha256(f"{prediction.id}|{market.yes_token_id}|BUY".encode()).hexdigest()
        if db.scalar(select(AgentOrder).where(AgentOrder.client_order_id == client_order_id)):
            continue
        if account and size_usd >= 1.0:
            decision = evaluate_proposal(proposal, policy, state)
            signal_status = "approved" if decision["approved"] else "rejected"
            reasons = decision["reasons"]
        else:
            decision = {"approved": False, "reasons": ["account_reconciliation_required_for_sizing"], "net_edge": proposal.net_edge}
            signal_status = "analysis_only"
            reasons = decision["reasons"]
        evaluated += 1
        signal = db.get(AgentSignal, prediction.id)
        previous_signature = (signal.status, signal.reasons) if signal else None
        if signal is None:
            signal = AgentSignal(prediction_id=prediction.id, market_id=prediction.market_id,
                token_id=market.yes_token_id, category=proposal.category, status=signal_status,
                model_probability=probability, market_ask=price, net_edge=proposal.net_edge,
                proposed_size_usd=size_usd, reasons=reasons, last_evaluated_at=utcnow())
            db.add(signal)
        else:
            signal.category = proposal.category; signal.status = signal_status
            signal.model_probability = probability; signal.market_ask = price
            signal.net_edge = proposal.net_edge; signal.proposed_size_usd = size_usd
            signal.reasons = reasons; signal.last_evaluated_at = utcnow()
        db.commit()
        if previous_signature != (signal_status, reasons) and signal_status == "rejected":
            _event(db, "worker_trade_rejected", "Autonomous risk supervisor rejected signal",
                   {"prediction_id": prediction.id, "reasons": reasons, "net_edge": proposal.net_edge}, "warning")
        if not decision["approved"]:
            continue
        if not (settings.live_trading_enabled and settings.agent_auto_execution_enabled and control.armed and not control.halted):
            signal.status = "approved_not_submitted"
            db.commit()
            if previous_signature != (signal.status, reasons):
                _event(db, "worker_signal_approved_not_submitted", "Signal passed risk checks; automatic execution is not enabled",
                       {"prediction_id": prediction.id, "net_edge": decision["net_edge"], "size_usd": size_usd})
            continue
        order_row = AgentOrder(client_order_id=client_order_id, market_id=prediction.market_id,
            token_id=market.yes_token_id, category=proposal.category, side="BUY",
            limit_price=price, size=size_usd / price, notional_usd=size_usd,
            mode="live", status="submitting", response={"prediction_id": prediction.id,
            "client_order_id": client_order_id, "submission_state": "persisted_before_network_call"})
        db.add(order_row)
        db.commit()
        db.refresh(order_row)
        adapter = PolymarketExecutionAdapter()
        try:
            response = adapter.submit_limit_buy(market.yes_token_id, price, size_usd / price)
        except Exception as exc:
            order_row.status = "submission_unknown"
            order_row.response = {**(order_row.response or {}), "submission_error": f"{type(exc).__name__}: {str(exc)[:180]}",
                                  "note": "Do not retry automatically: the exchange may have accepted the request before the connection failed."}
            db.commit()
            raise
        finally:
            adapter.close()
        order_id = response.get("orderID") or response.get("order_id") or response.get("id")
        if not order_id:
            order_row.status = "submitted_id_missing"
            order_row.response = {**(order_row.response or {}), "exchange_response": response,
                                  "note": "Exchange response did not include an order ID; execution is halted for reconciliation."}
            db.commit()
            raise RuntimeError("Exchange accepted-order response did not include an order ID")
        order_row.exchange_order_id = str(order_id)
        order_row.status = str(response.get("status") or "submitted")
        order_row.response = {**(order_row.response or {}), "exchange_response": response}
        signal.status = "submitted"
        signal.exchange_order_id = str(order_id)
        db.commit()
        _event(db, "worker_live_order_submitted", "Autonomous risk-approved limit order submitted",
               {"prediction_id": prediction.id, "exchange_order_id": order_id, "client_order_id": client_order_id}, "warning")
        submitted += 1
        # Re-evaluate remaining exposure after each accepted order.
        control.open_exposure_usd += size_usd
        control.open_positions += 1
        state["open_exposure_usd"] = control.open_exposure_usd
        state["open_positions"] = control.open_positions
    return len(markets), evaluated, submitted


def _stage16d_due(db: Session, event_type: str, interval_seconds: int) -> bool:
    latest = db.scalar(select(AgentEvent).where(AgentEvent.event_type == event_type)
                       .order_by(desc(AgentEvent.created_at)).limit(1))
    if latest is None: return True
    created = latest.created_at
    if created.tzinfo is None: created = created.replace(tzinfo=timezone.utc)
    return (utcnow() - created).total_seconds() >= max(60, interval_seconds)


async def run_cycle() -> dict[str, Any]:
    with SessionLocal() as db:
        worker = _worker_row(db)
        control = _control(db)
        previous_worker_id = worker.worker_id
        if previous_worker_id and previous_worker_id != WORKER_ID and control.armed:
            control.armed = False; control.halted = True; control.telemetry_valid = False
            control.halt_reason = "Worker process restarted; explicit operator re-arming is required"
            db.commit()
            _event(db, "worker_restart_risk_halt", control.halt_reason, {"previous_worker_id": previous_worker_id}, "critical")
            if settings.live_trading_enabled and settings.live_credentials_ready:
                try:
                    adapter = PolymarketExecutionAdapter()
                    try: cancel_result = adapter.cancel_all()
                    finally: adapter.close()
                    _event(db, "worker_restart_cancel_attempt", "Attempted to cancel resting orders after worker restart", cancel_result, "critical")
                except Exception as cancel_exc:
                    _event(db, "worker_restart_cancel_failed", "Could not confirm order cancellation after worker restart", {"error": type(cancel_exc).__name__}, "critical")
        worker.worker_id = WORKER_ID
        worker.heartbeat_at = utcnow()
        worker.status = "reconciling" if settings.live_trading_enabled and settings.live_credentials_ready else "public_scan_only"
        worker.last_error = None
        db.commit()
        account = None
        reconciliation_error = None
        if settings.live_trading_enabled and settings.live_credentials_ready:
            try:
                account = await asyncio.to_thread(_account_reconcile)
                was_armed = control.armed
                _update_equity_risk(db, control, account)
                if was_armed and control.halted:
                    try:
                        adapter = PolymarketExecutionAdapter()
                        try: cancel_result = adapter.cancel_all()
                        finally: adapter.close()
                        _event(db, "risk_limit_cancel_attempt", "Attempted to cancel resting orders after a hard risk limit was reached", cancel_result, "critical")
                    except Exception as cancel_exc:
                        _event(db, "risk_limit_cancel_failed", "Could not confirm resting-order cancellation after a hard risk limit was reached", {"error": type(cancel_exc).__name__}, "critical")
                # Persist latest fills/order states from exchange truth when available.
                open_by_id = {str(o.get("id") or o.get("order_id") or o.get("orderID")): o for o in account.get("open_orders", [])}
                open_ids = set(open_by_id)
                trades = account.get("trades", [])
                for order in db.scalars(select(AgentOrder).where(AgentOrder.mode == "live")).all():
                    matched_size = 0.0
                    matched_trades = []
                    open_entry = open_by_id.get(str(order.exchange_order_id)) if order.exchange_order_id else None
                    if open_entry is not None:
                        try: matched_size = float(open_entry.get("size_matched") or open_entry.get("sizeMatched") or 0.0)
                        except (TypeError, ValueError): matched_size = 0.0
                    for trade in trades:
                        if str(trade.get("taker_order_id") or trade.get("takerOrderId") or "") == str(order.exchange_order_id):
                            if open_entry is None: matched_size += float(trade.get("size") or trade.get("amount") or 0.0)
                            matched_trades.append(trade)
                        for maker in trade.get("maker_orders", trade.get("makerOrders", [])) or []:
                            if str(maker.get("order_id") or maker.get("orderId") or "") == str(order.exchange_order_id):
                                if open_entry is None: matched_size += float(maker.get("matched_amount") or maker.get("matchedAmount") or maker.get("size") or 0.0)
                                matched_trades.append(trade)
                    if matched_size >= order.size and order.size > 0:
                        order.status = "filled"
                    elif matched_size > 0 and open_entry is not None:
                        order.status = "partially_filled"
                    elif matched_size > 0:
                        order.status = "partially_filled_closed"
                    elif order.exchange_order_id and order.exchange_order_id in open_ids:
                        order.status = "open"
                    elif order.status in {"submitted", "open", "partially_filled"}:
                        order.status = "not_open_unmatched"
                    order.response = {**(order.response or {}), "last_reconciled_at": utcnow().isoformat(),
                                      "matched_size": matched_size, "matched_trade_count": len(matched_trades)}
                    prediction_id = (order.response or {}).get("prediction_id")
                    if prediction_id:
                        signal = db.get(AgentSignal, prediction_id)
                        if signal:
                            signal.status = order.status
                            signal.exchange_order_id = order.exchange_order_id
                db.commit()
            except Exception as exc:
                reconciliation_error = f"{type(exc).__name__}: {str(exc)[:180]}"
                worker.last_error = reconciliation_error
                control.telemetry_valid = False
                control.armed = False
                control.halted = True
                control.halt_reason = f"Account reconciliation failed: {type(exc).__name__}"
                db.commit()
                _event(db, "account_reconciliation_failed", control.halt_reason, {"error": str(exc)[:240]}, "critical")
                if settings.live_trading_enabled and settings.live_credentials_ready:
                    try:
                        adapter = PolymarketExecutionAdapter()
                        try: cancel_result = adapter.cancel_all()
                        finally: adapter.close()
                        _event(db, "reconciliation_failure_cancel_attempt", "Attempted to cancel all resting orders after reconciliation failure", cancel_result, "critical")
                    except Exception as cancel_exc:
                        _event(db, "reconciliation_failure_cancel_failed", "Could not confirm cancellation after reconciliation failure", {"error": type(cancel_exc).__name__}, "critical")
        else:
            control.telemetry_valid = False
            if control.armed:
                control.armed = False; control.halted = True
                control.halt_reason = "Live credentials or LIVE_TRADING_ENABLED missing"
            db.commit()
        settlement_result = {"checked": 0, "new_verified_settlements": 0, "errors": 0}
        evidence_result = {"total_inserted": 0, "inserted": {}}
        try:
            if _stage16d_due(db, "stage16d_settlement_scan", settings.agent_settlement_scan_seconds):
                settlement_result = await scan_and_verify_settlements(db, settings.agent_settlement_scan_limit)
                _event(db, "stage16d_settlement_scan", "Polymarket Gamma settlement verification cycle completed", settlement_result)
            if _stage16d_due(db, "stage16d_evidence_scan", settings.agent_evidence_refresh_seconds):
                evidence_result = await collect_external_evidence(db)
                _event(db, "stage16d_evidence_scan", "Independent event evidence collection cycle completed", evidence_result)
        except Exception as intelligence_exc:
            _event(db, "stage16d_intelligence_error", "Stage 16D intelligence cycle failed; trading remains subject to existing independent gates",
                   {"error": type(intelligence_exc).__name__, "detail": str(intelligence_exc)[:240]}, "warning")
        try:
            market_count, evaluated, submitted = await _scan_and_evaluate(db, control, account)
            worker.status = "running" if account else ("reconciliation_failed" if reconciliation_error else "public_scan_only")
            worker.markets_scanned = market_count
            worker.signals_evaluated = evaluated
            worker.orders_submitted += submitted
            worker.cycle_count += 1
            worker.last_cycle_at = utcnow()
            worker.heartbeat_at = utcnow()
            db.commit()
            return {"status": worker.status, "markets_scanned": market_count,
                    "verified_settlements": settlement_result,
                    "evidence_collection": evidence_result,
                    "signals_evaluated": evaluated, "orders_submitted": submitted}
        except Exception as exc:
            worker.status = "error"
            worker.last_error = f"{type(exc).__name__}: {str(exc)[:240]}"
            worker.heartbeat_at = utcnow()
            db.commit()
            if control.armed:
                control.armed = False; control.halted = True
                control.halt_reason = "Agent worker cycle failed; automatic trading halted"
                db.commit()
                _event(db, "worker_failure_risk_halt", control.halt_reason, {"error": worker.last_error}, "critical")
                if settings.live_trading_enabled and settings.live_credentials_ready:
                    try:
                        adapter = PolymarketExecutionAdapter()
                        try: cancel_result = adapter.cancel_all()
                        finally: adapter.close()
                        _event(db, "worker_failure_cancel_attempt", "Attempted to cancel resting orders after worker failure", cancel_result, "critical")
                    except Exception as cancel_exc:
                        _event(db, "worker_failure_cancel_failed", "Could not confirm resting-order cancellation after worker failure", {"error": type(cancel_exc).__name__}, "critical")
            raise


async def serve_forever() -> None:
    Base.metadata.create_all(bind=engine)
    log.info("PolyEdge autonomous worker started: %s", WORKER_ID)
    while True:
        try:
            result = await run_cycle()
            log.info("Agent cycle: %s", json.dumps(result, default=str))
        except Exception:
            log.exception("Agent cycle failed")
        await asyncio.sleep(max(5, min(int(settings.agent_poll_seconds), 300)))

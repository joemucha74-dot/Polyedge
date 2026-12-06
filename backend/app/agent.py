"""Stage 16 autonomous decision and risk-supervision primitives.

This module is intentionally pure: it never signs or submits an order. Every live
submission must pass the independent risk supervisor and an execution adapter.
"""
from dataclasses import dataclass, asdict
from datetime import datetime, timezone
from math import isfinite
from typing import Any


@dataclass(frozen=True)
class TradeProposal:
    market_id: str
    token_id: str
    category: str
    side: str
    probability: float
    limit_price: float
    size_usd: float
    spread: float
    liquidity_usd: float
    data_age_seconds: float
    fee_rate: float = 0.0
    slippage_estimate: float = 0.0

    @property
    def net_edge(self) -> float:
        if self.side.upper() == "BUY":
            return self.probability - self.limit_price - self.fee_rate - self.slippage_estimate
        return (1.0 - self.probability) - self.limit_price - self.fee_rate - self.slippage_estimate


def evaluate_proposal(proposal: TradeProposal, policy: dict[str, Any], state: dict[str, Any]) -> dict[str, Any]:
    """Fail-closed policy gate. A missing/invalid safety input rejects the trade."""
    reasons: list[str] = []
    numeric = [proposal.probability, proposal.limit_price, proposal.size_usd, proposal.spread,
               proposal.liquidity_usd, proposal.data_age_seconds, proposal.fee_rate, proposal.slippage_estimate]
    if not all(isfinite(float(x)) for x in numeric):
        reasons.append("non_finite_market_or_order_input")
    if not proposal.market_id or not proposal.token_id:
        reasons.append("missing_market_or_asset_identifier")
    if proposal.side.upper() != "BUY":
        reasons.append("unsupported_side_stage16_buy_only")
    if proposal.category not in {"sports", "other"}:
        reasons.append("unsupported_market_category")
    if not 0 < proposal.probability < 1 or not 0 < proposal.limit_price < 1:
        reasons.append("probability_or_price_out_of_range")
    if proposal.size_usd <= 0:
        reasons.append("invalid_order_size")
    if proposal.size_usd > float(policy["max_order_usd"]):
        reasons.append("per_order_limit_exceeded")
    if proposal.net_edge < float(policy["min_edge"]):
        reasons.append("net_edge_below_minimum")
    if proposal.spread > float(policy["max_spread"]):
        reasons.append("spread_too_wide")
    if proposal.liquidity_usd < proposal.size_usd * 5:
        reasons.append("insufficient_displayed_liquidity")
    if proposal.data_age_seconds > float(policy["max_data_age_seconds"]):
        reasons.append("stale_market_data")
    if state.get("halted", True):
        reasons.append("risk_supervisor_halted")
    if not state.get("armed", False):
        reasons.append("agent_not_armed")
    if state.get("daily_loss_usd", 0) >= float(policy["daily_loss_limit"]):
        reasons.append("daily_loss_limit_reached")
    if state.get("drawdown_pct", 0) >= float(policy["max_drawdown_pct"]):
        reasons.append("maximum_drawdown_reached")
    if state.get("open_positions", 0) >= int(policy["max_open_positions"]):
        reasons.append("maximum_open_positions_reached")
    if state.get("open_exposure_usd", 0) + proposal.size_usd > float(policy["max_open_exposure_usd"]):
        reasons.append("maximum_open_exposure_exceeded")
    if state.get("data_feed_healthy") is not True:
        reasons.append("market_data_health_not_confirmed")
    if state.get("account_reconciled") is not True:
        reasons.append("account_reconciliation_not_confirmed")
    return {"approved": not reasons, "reasons": reasons, "net_edge": proposal.net_edge,
            "proposal": asdict(proposal), "evaluated_at": datetime.now(timezone.utc).isoformat()}


def classify_market(event: dict[str, Any], market: dict[str, Any]) -> str:
    """Conservative sports classifier; everything else remains in the broad 'other' scope."""
    text = " ".join(str(x or "") for x in [event.get("category"), event.get("series"), event.get("sportsMarketType"),
        event.get("sport"), market.get("sportsMarketType"), market.get("category")]).lower()
    tags = event.get("tags") or market.get("tags") or []
    if isinstance(tags, list):
        text += " " + " ".join(str(t.get("label", t.get("name", t)) if isinstance(t, dict) else t).lower() for t in tags)
    sports_terms = ("sports", "sport", "nba", "nfl", "mlb", "nhl", "soccer", "football", "tennis", "ufc", "esports")
    return "sports" if any(term in text for term in sports_terms) else "other"

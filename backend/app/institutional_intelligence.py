"""PolyEdge Stages 22-25: auditable predictive, portfolio and decision intelligence.

All calculations are research/decision support. This module never places orders.
"""
from __future__ import annotations
from math import exp, log, sqrt
from typing import Any

EPS = 1e-6
EVENT_TEMPLATES = {
    "sports": {"id": "sports-event@2.0.0", "features": ["team_strength", "availability", "schedule", "market_prior"], "trained": False},
    "politics": {"id": "political-event@2.0.0", "features": ["polling", "calendar", "incumbency", "market_prior"], "trained": False},
    "macro": {"id": "macro-release@2.0.0", "features": ["consensus", "revision_risk", "release_calendar", "market_prior"], "trained": False},
    "crypto": {"id": "crypto-event@2.0.0", "features": ["spot_momentum", "volatility", "funding", "market_prior"], "trained": False},
    "entertainment": {"id": "cultural-event@2.0.0", "features": ["official_announcements", "release_calendar", "source_consensus", "market_prior"], "trained": False},
    "generic": {"id": "generic-event@2.0.0", "features": ["verified_evidence", "market_prior"], "trained": False},
}

def _clip(x: float, lo: float = EPS, hi: float = 1-EPS) -> float:
    return max(lo, min(hi, float(x)))

def _sigmoid(x: float) -> float:
    if x >= 0:
        z = exp(-min(x, 40)); return 1/(1+z)
    z = exp(max(x, -40)); return z/(1+z)

def event_type(question: str, category: str = "") -> str:
    s = f"{category} {question}".lower()
    rules = {
        "sports": ("nba", "nfl", "mlb", "nhl", "soccer", "football", "basketball", "tennis", "match", "team", "league"),
        "politics": ("election", "president", "senate", "congress", "governor", "polling"),
        "macro": ("fed", "fomc", "inflation", "cpi", "gdp", "unemployment", "interest rate"),
        "crypto": ("bitcoin", "ethereum", "crypto", "btc", "eth", "solana"),
        "entertainment": ("album", "movie", "film", "grammy", "oscar", "box office"),
    }
    for label, terms in rules.items():
        if any(term in s for term in terms): return label
    return "generic"

def predictive_update(prior: float, question: str, category: str, evidence: list[dict[str, Any]]) -> dict:
    """Bayesian log-odds update from explicitly supplied likelihood ratios.

    No text is scraped or interpreted as truth. Each evidence item must carry an
    auditable LR supplied by a trusted upstream process; repeated source groups
    are deduplicated and reliability/freshness temper the LR toward 1.
    """
    p0 = _clip(prior); log_odds = log(p0/(1-p0)); chosen = {}; rejected = []
    for item in evidence:
        sid = str(item.get("source_group") or item.get("source_id") or "").strip()
        if not sid:
            rejected.append({"reason": "missing_source_identity"}); continue
        try:
            lr = float(item.get("likelihood_ratio")); reliability = float(item.get("reliability", 0)); freshness = float(item.get("freshness", 1))
        except (TypeError, ValueError):
            rejected.append({"source": sid, "reason": "invalid_numeric_evidence"}); continue
        if not (0.05 <= lr <= 20 and 0 <= reliability <= 1 and 0 <= freshness <= 1):
            rejected.append({"source": sid, "reason": "evidence_out_of_bounds"}); continue
        weight = reliability * freshness
        candidate = {"source": sid, "lr": lr, "weight": weight, "tempered_lr": exp(log(lr)*weight),
                     "reliability": reliability, "freshness": freshness,
                     "direction": "supports_yes" if lr > 1.0001 else ("supports_no" if lr < .9999 else "neutral"),
                     "provenance": str(item.get("provenance") or "unspecified")[:300]}
        if sid not in chosen or candidate["weight"] > chosen[sid]["weight"]:
            if sid in chosen: rejected.append({"source": sid, "reason": "duplicate_source_group_lower_weight"})
            chosen[sid] = candidate
        else: rejected.append({"source": sid, "reason": "duplicate_source_group_lower_weight"})
    used = list(chosen.values())
    for item in used: log_odds += log(item["tempered_lr"])
    posterior = _sigmoid(log_odds)
    yes = sum(x["weight"] for x in used if x["lr"] > 1.0001)
    no = sum(x["weight"] for x in used if x["lr"] < .9999)
    directional = yes + no
    agreement = max(yes, no)/directional if directional else None
    conflict = bool(yes and no and agreement is not None and agreement < .70)
    return {"event_type": event_type(question, category), "specialist_model": EVENT_TEMPLATES[event_type(question, category)],
        "prior": p0, "posterior": posterior, "evidence_used": len(used), "evidence_rejected": rejected,
        "source_audit": used, "weighted_directional_agreement": agreement,
        "conflict_status": "conflicted" if conflict else ("aligned" if directional else "no_directional_evidence"),
        "probability_change": posterior-p0,
        "limitations": ["Event specialist is a feature template, not a trained model.",
            "Likelihood ratios must be independently justified and supplied with provenance.",
            "Bayesian updating does not establish predictive skill; validate prospectively and out of sample."]}

def portfolio_risk(positions: list[dict[str, Any]], bankroll: float) -> dict:
    if bankroll <= 0: raise ValueError("bankroll must be positive")
    rows=[]; gross=0.0; expected=0.0; variance=0.0; groups={}
    for i, pos in enumerate(positions):
        p=_clip(float(pos["model_probability"])); price=_clip(float(pos["market_price"]))
        stake=max(0.0,float(pos["notional_usd"]))
        if stake > bankroll*10: raise ValueError("position notional exceeds 10x bankroll safety bound")
        ev=stake*(p/price-1); payout=stake/price
        var=p*(1-p)*(payout**2)
        gross += stake; expected += ev; variance += var
        group=str(pos.get("risk_group") or pos.get("market_id") or f"position-{i+1}")
        g=groups.setdefault(group,{"notional_usd":0.0,"positions":0,"markets":set()})
        g["notional_usd"]+=stake; g["positions"]+=1; g["markets"].add(str(pos.get("market_id") or i))
        rows.append({"market_id":str(pos.get("market_id") or f"position-{i+1}"),"risk_group":group,
            "notional_usd":round(stake,2),"model_probability":p,"market_price":price,
            "expected_pnl_usd":round(ev,2),"max_loss_usd":round(stake,2),"edge":round(p-price,6)})
    group_rows=[{"risk_group":k,"notional_usd":round(v["notional_usd"],2),"positions":v["positions"],"market_count":len(v["markets"]),
        "bankroll_share":round(v["notional_usd"]/bankroll,6)} for k,v in groups.items()]
    concentration=max((x["bankroll_share"] for x in group_rows),default=0)
    return {"positions":rows,"bankroll_usd":round(bankroll,2),"gross_notional_usd":round(gross,2),
        "gross_bankroll_multiple":round(gross/bankroll,4),"expected_pnl_usd":round(expected,2),
        "independent_binary_variance_usd2":round(variance,2),"independent_binary_stddev_usd":round(sqrt(variance),2),
        "worst_case_loss_usd":round(gross,2),"worst_case_bankroll_share":round(gross/bankroll,6),
        "risk_groups":group_rows,"largest_group_bankroll_share":round(concentration,6),
        "stress_scenarios":[{"name":"all_positions_lose","pnl_usd":round(-gross,2)},
            {"name":"10_percent_markdown_on_gross_notional","pnl_usd":round(-gross*.10,2)}],
        "limitations":["Variance assumes independent binary outcomes; correlation is not estimated.",
            "No historical return series, liquidity unwind model, or covariance matrix was supplied.",
            "This is exposure analytics, not regulatory VaR, expected shortfall, or a trading risk limit."]}

def optimize_allocations(candidates: list[dict[str, Any]], bankroll: float, *, kelly_fraction: float=.10,
                         max_position_fraction: float=.02, max_total_fraction: float=.10,
                         min_net_edge: float=.02) -> dict:
    if bankroll <= 0: raise ValueError("bankroll must be positive")
    if not (0 < kelly_fraction <= .5 and 0 < max_position_fraction <= .25 and 0 < max_total_fraction <= .5):
        raise ValueError("allocation constraints outside safe configured bounds")
    ranked=[]
    for c in candidates:
        p=_clip(float(c["model_probability"])); price=_clip(float(c["market_price"]))
        fee=max(0.0,float(c.get("fee_rate",0))); slippage=max(0.0,float(c.get("slippage_rate",0)))
        net_price=min(.999999,price*(1+fee+slippage)); edge=p-net_price
        kelly=max(0.0,(p-net_price)/(1-net_price))
        score=kelly*kelly_fraction
        ranked.append({"market_id":str(c.get("market_id") or "unknown"),"model_probability":p,"market_price":price,
            "net_entry_price":net_price,"net_edge":edge,"full_kelly_fraction":kelly,
            "requested_fraction":min(score,max_position_fraction),"liquidity_usd":max(0,float(c.get("liquidity_usd",0)))})
    ranked.sort(key=lambda x:x["net_edge"],reverse=True)
    remaining=bankroll*max_total_fraction; allocations=[]
    for item in ranked:
        amount=min(bankroll*item["requested_fraction"],remaining,item["liquidity_usd"]*.02 if item["liquidity_usd"] else 0)
        if item["net_edge"] < min_net_edge: amount=0
        allocations.append({**item,"allocation_usd":round(amount,2),"allocation_fraction":round(amount/bankroll,6),
            "status":"research_candidate" if amount>0 else "not_allocated"})
        remaining-=amount
    total=sum(x["allocation_usd"] for x in allocations)
    return {"bankroll_usd":round(bankroll,2),"total_allocation_usd":round(total,2),
        "total_allocation_fraction":round(total/bankroll,6),"unallocated_budget_usd":round(bankroll-total,2),
        "constraints":{"kelly_fraction":kelly_fraction,"max_position_fraction":max_position_fraction,
            "max_total_fraction":max_total_fraction,"min_net_edge":min_net_edge,"liquidity_participation_cap":.02},
        "allocations":allocations,"execution_authorized":False,
        "limitations":["Kelly sizing is highly sensitive to probability error; fractional and capped sizing is used.",
            "Liquidity cap is a conservative heuristic, not an order-book execution simulation.",
            "Fees and slippage are user-supplied estimates; no order is created or submitted."]}

def execution_gate(*, live_trading_enabled: bool, auto_execution_enabled: bool, operator_armed: bool,
                   kill_switch_active: bool, validation_ready: bool, worker_healthy: bool,
                   explicit_order_approval: bool, market_liquid: bool, credentials_ready: bool) -> dict:
    checks={"live_trading_enabled":live_trading_enabled,"auto_execution_enabled":auto_execution_enabled,
        "operator_armed":operator_armed,"kill_switch_clear":not kill_switch_active,
        "validation_ready":validation_ready,"worker_healthy":worker_healthy,
        "explicit_order_approval":explicit_order_approval,"market_liquid":market_liquid,
        "credentials_ready":credentials_ready}
    blockers=[k for k,v in checks.items() if not v]
    return {"status":"blocked" if blockers else "eligible_for_separate_execution_review",
        "checks":checks,"blockers":blockers,"order_submitted":False,
        "notice":"This endpoint is a governance preflight only. It never signs, routes, or submits an order."}

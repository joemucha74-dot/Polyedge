"""Stage 16F: conservative entity resolution and decision diagnostics.

This module intentionally produces research candidates, never execution instructions.
"""
from __future__ import annotations
import re
from collections import Counter
from typing import Any

STOP = {"will", "the", "a", "an", "be", "is", "are", "to", "of", "in", "on", "by", "before", "after", "at", "for", "market", "win", "yes", "no"}

EVENT_MODELS = {
    "sports": {"model_id": "sports-event@1.0.0", "features": ["team_form", "availability", "schedule", "market_prior"], "status": "specialist_template_not_trained"},
    "politics": {"model_id": "political-event@1.0.0", "features": ["polling", "fundraising", "incumbency", "calendar", "market_prior"], "status": "specialist_template_not_trained"},
    "macro": {"model_id": "macro-release@1.0.0", "features": ["consensus_surprise", "revision_risk", "release_calendar", "market_prior"], "status": "specialist_template_not_trained"},
    "crypto": {"model_id": "crypto-event@1.0.0", "features": ["spot_momentum", "volatility", "funding", "market_prior"], "status": "specialist_template_not_trained"},
    "entertainment": {"model_id": "cultural-event@1.0.0", "features": ["official_announcements", "release_calendar", "source_consensus", "market_prior"], "status": "specialist_template_not_trained"},
    "generic": {"model_id": "generic-event@1.0.0", "features": ["market_prior", "verified_evidence"], "status": "research_baseline_only"},
}

POSITIVE = {"wins", "won", "confirmed", "approved", "passes", "passed", "increases", "rise", "rises", "surges", "leads", "ahead"}
NEGATIVE = {"loses", "lost", "rejected", "denied", "fails", "failed", "decreases", "fall", "falls", "drops", "trails", "behind"}

def normalize(text: str) -> str:
    return " ".join(re.findall(r"[a-z0-9]+", (text or "").lower()))

def tokens(text: str) -> set[str]:
    return {x for x in normalize(text).split() if len(x) > 1 and x not in STOP}

def resolve_entity(query: str, candidates: list[dict[str, Any]], threshold: float = .65, margin: float = .12) -> dict:
    """Resolve only a strong unique name/alias match; never silently pick a tie."""
    q = normalize(query)
    scored = []
    for c in candidates:
        names = [str(c.get("name") or "")] + [str(x) for x in c.get("aliases", [])]
        score = 1.0 if q and any(q == normalize(n) for n in names) else 0.0
        if score == 0:
            qt = tokens(query)
            best = 0.0
            for name in names:
                nt = tokens(name)
                if qt and nt:
                    best = max(best, len(qt & nt) / len(qt | nt), (len(qt & nt) / len(qt)) * 0.80 if qt.issubset(nt) else 0.0)
            score = best
        scored.append((score, c))
    scored.sort(key=lambda x: x[0], reverse=True)
    if not scored or scored[0][0] < threshold:
        return {"status": "unresolved", "confidence": scored[0][0] if scored else 0.0, "entity": None}
    second = scored[1][0] if len(scored) > 1 else 0.0
    if scored[0][0] - second < margin:
        return {"status": "ambiguous", "confidence": scored[0][0], "runner_up": second, "entity": None}
    return {"status": "resolved", "confidence": scored[0][0], "entity": scored[0][1]}

def classify_event(question: str, category: str | None = None) -> str:
    text = normalize(f"{category or ''} {question}")
    rules = [("sports", {"nba", "nfl", "mlb", "nhl", "soccer", "football", "basketball", "tennis", "team", "match", "game", "champions", "league"}),
             ("politics", {"election", "president", "senate", "congress", "governor", "primary", "vote", "poll"}),
             ("macro", {"fed", "fomc", "inflation", "cpi", "gdp", "jobs", "unemployment", "interest", "rate"}),
             ("crypto", {"bitcoin", "ethereum", "crypto", "btc", "eth", "solana"}),
             ("entertainment", {"album", "movie", "film", "grammy", "oscar", "spotify", "box office"})]
    words = set(text.split())
    for label, terms in rules:
        if words & terms or any(term in text for term in terms if " " in term):
            return label
    return "generic"

def evidence_consensus(evidence: list[dict[str, Any]]) -> dict:
    """Score agreement from explicit directional language; neutral/ambiguous items abstain."""
    votes = []
    for item in evidence:
        text = normalize(f"{item.get('title','')} {item.get('summary','')}")
        words = set(text.split())
        pos, neg = len(words & POSITIVE), len(words & NEGATIVE)
        direction = 1 if pos > neg else (-1 if neg > pos else 0)
        weight = max(0.0, min(1.0, float(item.get("credibility_score", 0.0))))
        if direction and weight:
            votes.append((direction, weight))
    total = sum(w for _, w in votes)
    if not total:
        return {"status": "no_directional_evidence", "agreement": None, "conflict": None, "effective_sources": 0, "direction": 0}
    positive = sum(w for d,w in votes if d > 0)
    negative = sum(w for d,w in votes if d < 0)
    agreement = max(positive, negative) / total
    return {"status": "conflicted" if agreement < .70 else "aligned", "agreement": round(agreement, 4),
            "conflict": round(1-agreement, 4), "effective_sources": len(votes), "direction": 1 if positive > negative else -1}

def decision_candidate(question: str, category: str | None, probability: float, market_price: float,
                       dispersion: float, evidence: list[dict[str, Any]], validation: dict) -> dict:
    event_type = classify_event(question, category)
    consensus = evidence_consensus(evidence)
    edge = float(probability) - float(market_price)
    validation_ok = validation.get("status") == "evaluated" and (validation.get("brier_skill_vs_market_prior") or 0) > 0 and validation.get("test_n", 0) >= 20
    evidence_ok = consensus["status"] != "conflicted"
    # The present event templates are not trained. This score ranks research candidates only.
    confidence = max(0.0, min(1.0, (1.0-float(dispersion)) * (consensus.get("agreement") or .5)))
    eligible = bool(validation_ok and evidence_ok and abs(edge) >= .06 and confidence >= .50)
    reasons = []
    if not validation_ok: reasons.append("No positive out-of-sample validation gate")
    if not evidence_ok: reasons.append("Conflicting directional evidence")
    if abs(edge) < .06: reasons.append("Absolute model-to-market gap below 6% research threshold")
    if confidence < .50: reasons.append("Confidence proxy below research threshold")
    return {"event_type": event_type, "specialist_model": EVENT_MODELS[event_type], "model_probability": round(float(probability), 6),
            "market_probability": round(float(market_price), 6), "raw_edge": round(edge, 6), "confidence_proxy": round(confidence, 4),
            "evidence_consensus": consensus, "validation_gate_passed": validation_ok,
            "research_candidate": eligible, "paper_only": True, "live_execution_authorized": False,
            "block_reasons": reasons or ["Research gates passed; prospective paper observation only"]}

"""Stage 16D provenance-aware evidence ingestion and authoritative settlement checks."""
from __future__ import annotations
import asyncio
import hashlib
import json
import re
import xml.etree.ElementTree as ET
from datetime import datetime, timezone
from email.utils import parsedate_to_datetime
from typing import Any
from urllib.parse import urlparse
import httpx
from sqlalchemy import select, desc
from sqlalchemy.orm import Session
from .config import settings
from .models import (EventEvidence, Market, Prediction, VerifiedSettlement,
                     VerifiedPredictionOutcome, utcnow)

GAMMA = "https://gamma-api.polymarket.com"
FRED = "https://api.stlouisfed.org/fred/series/observations"
ODDS = "https://api.the-odds-api.com/v4/sports"


def _json_array(value: Any) -> list:
    if isinstance(value, list): return value
    if isinstance(value, str):
        try:
            parsed = json.loads(value)
            return parsed if isinstance(parsed, list) else []
        except (ValueError, TypeError): return []
    return []


def parse_gamma_resolution(market: dict[str, Any]) -> dict | None:
    """Return a binary YES/NO outcome only when Gamma explicitly marks it resolved."""
    if not isinstance(market, dict) or market.get("closed") is not True:
        return None
    statuses = [str(market.get(k) or "").strip().lower() for k in
                ("umaResolutionStatus", "uma_resolution_status", "resolutionStatus", "resolution_status")]
    if "resolved" not in statuses:
        return None
    outcomes = [str(x).strip().lower() for x in _json_array(market.get("outcomes"))]
    prices_raw = _json_array(market.get("outcomePrices"))
    if len(outcomes) != 2 or len(prices_raw) != 2 or set(outcomes) != {"yes", "no"}:
        return None
    try: prices = [float(x) for x in prices_raw]
    except (TypeError, ValueError): return None
    if any(not 0 <= x <= 1 for x in prices): return None
    yes_i = outcomes.index("yes")
    no_i = outcomes.index("no")
    # Strict one-hot settlement: avoid treating interim/ambiguous payout vectors as truth.
    if abs(prices[yes_i] - 1.0) <= 0.001 and abs(prices[no_i]) <= 0.001:
        outcome = 1
    elif abs(prices[no_i] - 1.0) <= 0.001 and abs(prices[yes_i]) <= 0.001:
        outcome = 0
    else:
        return None
    resolved_at_raw = (market.get("umaEndDate") or market.get("resolvedAt") or
                       market.get("closedTime") or market.get("closed_time") or market.get("closedAt"))
    resolved_at = _parse_datetime(resolved_at_raw)
    # Without an authoritative resolution timestamp we cannot prevent post-resolution
    # forecasts from leaking into the training cohort, so fail closed.
    if resolved_at is None:
        return None
    return {"outcome": outcome, "resolved_at": resolved_at,
            "status": statuses, "prices": prices, "outcomes": outcomes}


def _parse_datetime(value: Any) -> datetime | None:
    if not value: return None
    try:
        dt = datetime.fromisoformat(str(value).replace("Z", "+00:00"))
        return dt if dt.tzinfo else dt.replace(tzinfo=timezone.utc)
    except (TypeError, ValueError): return None


def _canonical_hash(value: Any) -> str:
    raw = json.dumps(value, sort_keys=True, separators=(",", ":"), ensure_ascii=False, default=str)
    return hashlib.sha256(raw.encode()).hexdigest()


def verify_gamma_payload(market_id: str, payload: dict) -> dict | None:
    if payload.get("id") is None or str(payload.get("id")) != str(market_id):
        return None
    resolution = parse_gamma_resolution(payload)
    if not resolution: return None
    return {**resolution, "market_id": str(market_id), "authority": "polymarket_gamma_api",
            "source_url": f"{GAMMA}/markets/{market_id}",
            "raw_payload_hash": _canonical_hash(payload),
            "verification_method": "gamma_closed_resolved_one_hot_yes_no_v1"}


async def fetch_gamma_market(market_id: str) -> dict | None:
    async with httpx.AsyncClient(timeout=12.0, headers={"User-Agent": "PolyEdge/16.3 settlement-verifier"}) as client:
        response = await client.get(f"{GAMMA}/markets/{market_id}")
        if response.status_code == 404: return None
        response.raise_for_status()
        data = response.json()
        return data if isinstance(data, dict) else None


def persist_verified_settlement(db: Session, verified: dict) -> bool:
    market_id = verified["market_id"]
    existing = db.get(VerifiedSettlement, market_id)
    if existing:
        # Settlements are immutable. A conflicting authoritative response is surfaced, never overwritten.
        if existing.outcome != verified["outcome"] or existing.raw_payload_hash != verified["raw_payload_hash"]:
            raise ValueError(f"Conflicting authoritative settlement payload for market {market_id}")
        return False
    row = VerifiedSettlement(market_id=market_id, outcome=int(verified["outcome"]),
        authority=verified["authority"], source_url=verified["source_url"],
        resolved_at=verified["resolved_at"], verified_at=utcnow(),
        raw_payload_hash=verified["raw_payload_hash"],
        verification_method=verified["verification_method"],
        raw_status={"statuses": verified["status"], "outcomes": verified["outcomes"], "prices": verified["prices"]})
    db.add(row)
    predictions = db.scalars(select(Prediction).where(Prediction.market_id == market_id)).all()
    for prediction in predictions:
        created = prediction.created_at
        if created.tzinfo is None: created = created.replace(tzinfo=timezone.utc)
        if created <= verified["resolved_at"]:
            current = db.get(VerifiedPredictionOutcome, prediction.id)
            if current is None:
                db.add(VerifiedPredictionOutcome(prediction_id=prediction.id, market_id=market_id,
                    outcome=int(verified["outcome"]), settlement_verified_at=utcnow(),
                    settlement_source=verified["authority"]))
            elif current.outcome != int(verified["outcome"]):
                raise ValueError(f"Conflicting verified outcome for prediction {prediction.id}")
    db.commit()
    return True


async def scan_and_verify_settlements(db: Session, limit: int = 100) -> dict:
    """Poll previously observed markets; only Gamma-confirmed resolutions become training labels."""
    market_ids = db.scalars(select(Market.id).join(Prediction, Prediction.market_id == Market.id)
        .where(~Market.id.in_(select(VerifiedSettlement.market_id)))
        .group_by(Market.id).order_by(desc(Market.updated_at)).limit(max(1, min(limit, 500)))).all()
    semaphore = asyncio.Semaphore(8)
    async def one(mid):
        async with semaphore:
            try:
                payload = await fetch_gamma_market(mid)
                return mid, verify_gamma_payload(mid, payload) if payload else None, None
            except Exception as exc:
                return mid, None, type(exc).__name__
    results = await asyncio.gather(*(one(mid) for mid in market_ids))
    verified_count = 0; failures = 0
    for mid, verified, error in results:
        if error: failures += 1
        if verified:
            try:
                verified_count += int(persist_verified_settlement(db, verified))
            except ValueError:
                failures += 1
    return {"checked": len(market_ids), "new_verified_settlements": verified_count,
            "errors": failures, "authority": "Polymarket Gamma API"}


def _terms(text: str) -> set[str]:
    stop = {"will", "the", "and", "for", "with", "from", "this", "that", "what", "when", "who", "how", "does", "have", "has", "into", "over", "under", "before", "after", "2026", "2027"}
    return {x for x in re.findall(r"[a-z0-9]{3,}", (text or "").lower()) if x not in stop}


def _relevance(question: str, title: str, summary: str = "") -> float:
    q = _terms(question); e = _terms(f"{title} {summary}")
    if not q or not e: return 0.0
    overlap = q & e
    return min(1.0, len(overlap) / max(2, min(5, len(q)))) if len(overlap) >= 2 else 0.0


def _store_evidence(db: Session, source_id: str, publisher: str, url: str,
                    title: str, summary: str, kind: str, credibility: float,
                    published_at: datetime | None, payload: dict, markets: list[Market]) -> bool:
    if not title or not url or not url.startswith("https://"): return False
    digest = _canonical_hash({"source": source_id, "url": url, "title": title, "summary": summary, "payload": payload})
    existing = db.scalar(select(EventEvidence).where(EventEvidence.content_hash == digest))
    best_market = None; best_score = 0.0
    for market in markets:
        score = _relevance(market.question, title, summary)
        if score > best_score: best_market, best_score = market, score
    if existing:
        # Refresh retrieval freshness and allow a previously unlinked record to acquire
        # a market link after the worker's first discovery pass.
        existing.retrieved_at = utcnow()
        if existing.market_id is None and best_market is not None and best_score >= 0.40:
            existing.market_id = best_market.id
            existing.relevance_score = best_score
        return False
    db.add(EventEvidence(market_id=best_market.id if best_score >= 0.40 else None,
        source_id=source_id, publisher=publisher, source_url=url, title=title[:2000],
        summary=(summary or "")[:6000], evidence_type=kind, credibility_score=max(0.0, min(1.0, credibility)),
        published_at=published_at, retrieved_at=utcnow(), payload=payload,
        content_hash=digest, relevance_score=best_score if best_score >= 0.40 else 0.0))
    return True


async def collect_external_evidence(db: Session) -> dict:
    """Optional evidence adapters. Missing API keys simply disable that adapter."""
    markets = db.scalars(select(Market).order_by(desc(Market.updated_at)).limit(500)).all()
    inserted = {"fred": 0, "sports_scores": 0, "rss": 0}
    async with httpx.AsyncClient(timeout=15.0, headers={"User-Agent": "PolyEdge/16.3 evidence-collector"}) as client:
        if settings.fred_api_key:
            for series, label, aliases in [("CPIAUCSL", "US CPI", "inflation consumer price index prices"),
                                  ("UNRATE", "US unemployment rate", "unemployment jobless employment"),
                                  ("FEDFUNDS", "US federal funds rate", "federal reserve interest rates central bank"),
                                  ("GDP", "US GDP", "gross domestic product economic growth")]:
                try:
                    r = await client.get(FRED, params={"series_id": series, "api_key": settings.fred_api_key,
                        "file_type": "json", "sort_order": "desc", "limit": 2})
                    r.raise_for_status(); body = r.json(); obs = body.get("observations") or []
                    if not obs: continue
                    latest = obs[0]; title = f"{label}: {latest.get('value')} ({latest.get('date')})"
                    inserted["fred"] += int(_store_evidence(db, "fred:"+series, "Federal Reserve Bank of St. Louis (FRED)",
                        f"https://fred.stlouisfed.org/series/{series}", title,
                        f"Latest published observation for FRED series {series}; related terms: {aliases}. Observation date: {latest.get('date')}.",
                        "economic_observation", 0.98, _parse_datetime(latest.get("realtime_start") or latest.get("date")),
                        {"series_id": series, "observation": latest,
                         "release_vintage_date": latest.get("realtime_start")}, markets))
                except Exception:
                    continue
        if settings.the_odds_api_key:
            keys = [x.strip() for x in settings.agent_odds_sport_keys.split(",") if x.strip()][:12]
            for sport in keys:
                try:
                    r = await client.get(f"{ODDS}/{sport}/scores", params={"daysFrom": 3},
                        headers={"x-api-key": settings.the_odds_api_key})
                    r.raise_for_status()
                    for game in r.json() if isinstance(r.json(), list) else []:
                        if not game.get("completed"): continue
                        title = f"{game.get('away_team')} vs {game.get('home_team')} final score"
                        scores = game.get("scores") or []
                        summary = "; ".join(f"{x.get('name')}: {x.get('score')}" for x in scores)
                        inserted["sports_scores"] += int(_store_evidence(db, "odds-api:"+sport, "The Odds API",
                            f"{ODDS}/{sport}/scores", title, summary, "sports_result_aggregator", 0.72,
                            None, {"event": game, "commence_time": game.get("commence_time")}, markets))
                except Exception:
                    continue
        try: feeds = json.loads(settings.agent_rss_feeds_json or "[]")
        except (ValueError, TypeError): feeds = []
        for feed in feeds[:20] if isinstance(feeds, list) else []:
            url = str(feed.get("url") or "")
            parsed = urlparse(url)
            if parsed.scheme != "https" or not parsed.hostname: continue
            publisher = str(feed.get("publisher") or parsed.hostname)[:200]
            source_id = "rss:" + parsed.hostname
            credibility = float(feed.get("credibility", 0.70))
            try:
                r = await client.get(url); r.raise_for_status()
                root = ET.fromstring(r.content)
                entries = root.findall(".//item")[:30]
                for entry in entries:
                    def val(tag):
                        node = entry.find(tag)
                        return (node.text or "").strip() if node is not None else ""
                    title, link, summary = val("title"), val("link"), val("description")
                    published = None
                    try: published = parsedate_to_datetime(val("pubDate")).astimezone(timezone.utc)
                    except Exception: pass
                    inserted["rss"] += int(_store_evidence(db, source_id, publisher, link or url,
                        title, summary, "news_rss", credibility, published,
                        {"feed_url": url}, markets))
            except Exception:
                continue
    db.commit()
    return {"inserted": inserted, "total_inserted": sum(inserted.values()),
            "adapters_enabled": {"fred": bool(settings.fred_api_key),
                "sports_scores": bool(settings.the_odds_api_key), "rss": bool(settings.agent_rss_feeds_json and settings.agent_rss_feeds_json != "[]")},
            "policy": "Evidence is contextual and does not independently alter forecast probabilities or authorize execution."}

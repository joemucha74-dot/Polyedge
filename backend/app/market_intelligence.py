"""Public Polymarket market discovery and conservative normalization."""
from typing import Any
import httpx
import json
from .agent import classify_market

GAMMA = "https://gamma-api.polymarket.com"

def normalize_outcome_tokens(market: dict[str, Any]) -> dict[str, Any]:
    """Resolve only explicit binary YES/NO outcome assets; never guess token order."""
    tokens = market.get("tokens") or []
    if isinstance(tokens, str):
        try: tokens = json.loads(tokens)
        except (ValueError, TypeError): tokens = []
    if not tokens:
        raw_ids = market.get("clobTokenIds") or market.get("clob_token_ids") or []
        raw_outcomes = market.get("outcomes") or []
        try:
            if isinstance(raw_ids, str): raw_ids = json.loads(raw_ids)
            if isinstance(raw_outcomes, str): raw_outcomes = json.loads(raw_outcomes)
            if isinstance(raw_ids, list) and isinstance(raw_outcomes, list) and len(raw_ids) == len(raw_outcomes):
                tokens = [{"token_id": token, "outcome": outcome} for token, outcome in zip(raw_ids, raw_outcomes)]
        except (ValueError, TypeError):
            tokens = []
    token_ids = [str(t.get("token_id") or t.get("tokenId") or "") for t in tokens if isinstance(t, dict)]
    yes_token_id = next((str(t.get("token_id") or t.get("tokenId")) for t in tokens if isinstance(t, dict) and str(t.get("outcome", "")).strip().lower() == "yes"), None)
    no_token_id = next((str(t.get("token_id") or t.get("tokenId")) for t in tokens if isinstance(t, dict) and str(t.get("outcome", "")).strip().lower() == "no"), None)
    binary_market = bool(yes_token_id and no_token_id and len(token_ids) == 2)
    return {"token_ids": token_ids, "yes_token_id": yes_token_id,
            "no_token_id": no_token_id, "binary_market": binary_market}


async def discover_markets(limit: int = 100, offset: int = 0, category: str = "all") -> dict[str, Any]:
    limit = max(1, min(int(limit), 100))
    offset = max(0, int(offset))
    params = {"active": "true", "closed": "false", "limit": limit, "offset": offset,
              "order": "volume_24hr", "ascending": "false"}
    async with httpx.AsyncClient(timeout=15.0, headers={"User-Agent": "PolyEdge/16.0 research-terminal"}) as client:
        response = await client.get(f"{GAMMA}/events", params=params)
        response.raise_for_status()
        events = response.json()
    rows = []
    for event in events if isinstance(events, list) else []:
        for market in event.get("markets") or []:
            if market.get("closed") or market.get("active") is False:
                continue
            category_name = classify_market(event, market)
            if category not in ("all", category_name):
                continue
            token_data = normalize_outcome_tokens(market)
            rows.append({
                "market_id": str(market.get("id") or market.get("conditionId") or ""),
                "condition_id": market.get("conditionId") or market.get("condition_id"),
                "event_id": str(event.get("id") or ""),
                "question": market.get("question") or event.get("title") or "Untitled market",
                "slug": market.get("slug") or event.get("slug"),
                "category": category_name,
                "volume_24h": _number(market.get("volume24hr") or market.get("volume_24hr")),
                "liquidity": _number(market.get("liquidity")),
                "active": bool(market.get("active", True)),
                "enable_order_book": bool(market.get("enableOrderBook", market.get("enable_order_book", False))),
                "token_ids": token_data["token_ids"],
                "yes_token_id": token_data["yes_token_id"],
                "no_token_id": token_data["no_token_id"],
                "binary_market": token_data["binary_market"],
                "end_date": market.get("endDate") or market.get("end_date_iso"),
                "source": "polymarket_gamma_api",
            })
    rows.sort(key=lambda x: (x["volume_24h"] or 0), reverse=True)
    return {"source": "Polymarket Gamma API", "count": len(rows), "category": category, "markets": rows,
            "warning": "Public market discovery only. A discovered market is not necessarily tradable or suitable for execution."}

def _number(value: Any) -> float | None:
    try:
        return float(value) if value is not None else None
    except (TypeError, ValueError):
        return None


async def fetch_orderbook(token_id: str) -> dict[str, Any]:
    """Fetch a public CLOB book and normalize top-of-book prices and visible depth."""
    async with httpx.AsyncClient(timeout=10.0, headers={"User-Agent": "PolyEdge/16.0 research-terminal"}) as client:
        response = await client.get("https://clob.polymarket.com/book", params={"token_id": token_id})
        response.raise_for_status()
        book = response.json()
    bids = sorted((x for x in (book.get("bids") or []) if _number(x.get("price")) is not None), key=lambda x: float(x["price"]), reverse=True)
    asks = sorted((x for x in (book.get("asks") or []) if _number(x.get("price")) is not None), key=lambda x: float(x["price"]))
    if not bids or not asks:
        return {"available": False, "reason": "empty_or_one_sided_orderbook"}
    bid, ask = float(bids[0]["price"]), float(asks[0]["price"])
    bid_depth = sum(float(x.get("size", 0) or 0) * float(x.get("price", 0) or 0) for x in bids[:5])
    ask_depth = sum(float(x.get("size", 0) or 0) * float(x.get("price", 0) or 0) for x in asks[:5])
    return {"available": True, "best_bid": bid, "best_ask": ask, "spread": ask-bid,
            "midpoint": (ask+bid)/2, "bid_depth_usd": bid_depth, "ask_depth_usd": ask_depth,
            "depth_imbalance": (bid_depth-ask_depth)/(bid_depth+ask_depth) if bid_depth+ask_depth else 0.0,
            "observed_at": __import__("datetime").datetime.now(__import__("datetime").timezone.utc).isoformat()}

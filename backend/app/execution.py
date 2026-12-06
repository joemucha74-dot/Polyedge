"""Polymarket SDK adapter. Authenticated operations are lazy and server-side only."""
from typing import Any
from .config import settings

class LiveExecutionUnavailable(RuntimeError):
    pass

class PolymarketExecutionAdapter:
    def __init__(self):
        if not settings.live_trading_enabled:
            raise LiveExecutionUnavailable("LIVE_TRADING_ENABLED is false")
        if not settings.live_credentials_ready:
            raise LiveExecutionUnavailable("Polymarket signing key and deposit wallet are not configured")
        try:
            from polymarket import SecureClient
        except ImportError as exc:
            raise LiveExecutionUnavailable("Install the official polymarket-client SDK before enabling live execution") from exc
        try:
            self.client = SecureClient.create(private_key=settings.polymarket_private_key, wallet=settings.polymarket_deposit_wallet)
            self._context = self.client
            self._context.__enter__()
        except Exception as exc:
            raise LiveExecutionUnavailable(f"Polymarket account authentication failed: {type(exc).__name__}") from exc

    @staticmethod
    def _dump(value: Any) -> Any:
        if hasattr(value, "model_dump"):
            return value.model_dump(mode="json")
        if isinstance(value, dict):
            return value
        if isinstance(value, (list, tuple)):
            return [PolymarketExecutionAdapter._dump(x) for x in value]
        if hasattr(value, "__iter__") and not isinstance(value, (str, bytes)):
            try: return [PolymarketExecutionAdapter._dump(x) for x in value]
            except TypeError: pass
        if hasattr(value, "__dict__"):
            return {k: PolymarketExecutionAdapter._dump(v) for k, v in vars(value).items() if not k.startswith("_")}
        return value

    def _method(self, *names: str):
        for name in names:
            method = getattr(self.client, name, None)
            if callable(method): return method
        raise LiveExecutionUnavailable(f"Installed Polymarket SDK lacks required account method: {'/'.join(names)}")

    def reconcile_account(self) -> dict[str, Any]:
        """Read positions, open orders, portfolio value and collateral; fail closed on omissions."""
        try:
            def collect(result):
                if hasattr(result, "iter_items"):
                    return [self._dump(x) for x in result.iter_items()]
                if isinstance(result, (list, tuple)):
                    return [self._dump(x) for x in result]
                if isinstance(result, dict):
                    return [self._dump(x) for x in result.get("data", [])]
                rows = []
                try:
                    for page in result:
                        items = getattr(page, "items", None)
                        if items is not None:
                            rows.extend(self._dump(x) for x in items)
                        else:
                            rows.append(self._dump(page))
                except TypeError:
                    pass
                return rows
            positions = collect(self._method("list_positions")(status="OPEN", full_history=True, page_size=200))
            orders = collect(self._method("list_open_orders", "get_open_orders")())
            trades = collect(self._method("list_account_trades", "list_trades")())
            portfolio = self._dump(self._method("get_portfolio_value")())
            balance = self._dump(self._method("get_balance_allowance")(asset_type="COLLATERAL"))
            if not isinstance(portfolio, dict) or not isinstance(balance, dict):
                raise ValueError("Account value response is incomplete")
            def number(obj, *keys):
                for key in keys:
                    if isinstance(obj, dict) and obj.get(key) is not None:
                        try: return float(obj[key])
                        except (TypeError, ValueError): pass
                return None
            cash_raw = number(balance, "balance", "available_balance")
            # CLOB collateral balance is denominated in six-decimal token base units.
            cash = cash_raw / 1_000_000 if cash_raw is not None else None
            position_value = sum(number(x, "current_value", "currentValue") or 0.0 for x in positions)
            if position_value == 0.0:
                position_value = number(portfolio, "value", "portfolio_value", "total_value")
            if cash is None or position_value is None:
                raise ValueError("Could not verify both collateral balance and portfolio value")
            exposure = sum(number(x, "current_value", "currentValue") or 0.0 for x in positions)
            pending = 0.0
            for order in orders:
                price = number(order, "price", "limit_price") or 0.0
                original = number(order, "original_size", "size", "originalSize") or 0.0
                matched = number(order, "size_matched", "sizeMatched") or 0.0
                pending += max(0.0, original - matched) * price
            open_positions = sum(1 for x in positions if (number(x, "current_size", "size", "currentSize") or 0.0) > 0)
            return {"positions": positions, "open_orders": orders, "trades": trades, "cash_usd": cash,
                    "position_value_usd": position_value, "equity_usd": cash + position_value,
                    "open_exposure_usd": exposure + pending, "open_positions": open_positions,
                    "open_order_count": len(orders), "reconciled_at": __import__("datetime").datetime.now(__import__("datetime").timezone.utc).isoformat()}
        except Exception as exc:
            raise LiveExecutionUnavailable(f"Account reconciliation failed: {type(exc).__name__}: {str(exc)[:180]}") from exc

    def submit_limit_buy(self, token_id: str, price: float, size: float) -> dict[str, Any]:
        try:
            result = self._method("place_limit_order")(token_id, side="BUY", price=price, size=size)
            dumped = self._dump(result)
            return dumped if isinstance(dumped, dict) else {"result": str(dumped)}
        except Exception as exc:
            raise LiveExecutionUnavailable(f"Polymarket order submission failed: {type(exc).__name__}: {str(exc)[:180]}") from exc

    def cancel_all(self) -> dict[str, Any]:
        try:
            result = self._method("cancel_all_orders", "cancel_all")()
            dumped = self._dump(result)
            return dumped if isinstance(dumped, dict) else {"result": str(dumped)}
        except Exception as exc:
            raise LiveExecutionUnavailable(f"Order cancellation failed: {type(exc).__name__}: {str(exc)[:180]}") from exc

    def close(self) -> None:
        if getattr(self, "_context", None) is not None:
            try: self._context.__exit__(None, None, None)
            finally: self._context = None

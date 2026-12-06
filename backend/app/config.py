from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    database_url: str = "postgresql+psycopg://polyedge:polyedge@localhost:5432/polyedge"
    cors_origins: str = "http://localhost:5500,http://127.0.0.1:5500"
    app_env: str = "development"

    # Stage 16: live execution is deliberately opt-in and defaults to locked.
    live_trading_enabled: bool = False
    agent_auto_execution_enabled: bool = False
    agent_poll_seconds: int = 20
    agent_market_scan_limit: int = 100
    agent_max_forecast_age_seconds: int = 900
    agent_forecast_refresh_seconds: int = 300
    agent_snapshot_interval_seconds: int = 300
    agent_forecast_min_history: int = 5
    agent_forecast_min_resolved_n: int = 30
    agent_quant_validation_min_n: int = 100
    agent_fee_buffer: float = 0.02
    agent_fractional_kelly: float = 0.10
    agent_settlement_scan_seconds: int = 900
    agent_settlement_scan_limit: int = 100
    fred_api_key: str = ""
    the_odds_api_key: str = ""
    agent_odds_sport_keys: str = "basketball_nba,soccer_epl,americanfootball_nfl,baseball_mlb"
    agent_rss_feeds_json: str = "[]"
    agent_evidence_refresh_seconds: int = 900
    agent_admin_key: str = ""
    polymarket_private_key: str = ""
    polymarket_deposit_wallet: str = ""

    # Stage 17 monetisation: billing stays disabled until a verified provider is configured.
    monetization_enabled: bool = True
    billing_provider: str = "manual"
    billing_secret_key: str = ""
    billing_webhook_secret: str = ""
    billing_currency: str = "USD"
    billing_success_url: str = "https://example.com/billing/success"
    billing_cancel_url: str = "https://example.com/billing/cancel"
    billing_payment_plans_json: str = "{}"
    billing_prices_json: str = "{}"
    affiliate_commission_rate: float = 0.15
    public_api_enabled: bool = True
    customer_portal_enabled: bool = True
    session_secret: str = ""
    auth_email_from: str = ""
    auth_smtp_host: str = ""
    auth_smtp_port: int = 587
    auth_smtp_username: str = ""
    auth_smtp_password: str = ""
    auth_smtp_starttls: bool = True
    auth_public_base_url: str = ""

    model_config = SettingsConfigDict(env_file=".env", extra="ignore")

    @property
    def allowed_origins(self) -> list[str]:
        return [x.strip() for x in self.cors_origins.split(",") if x.strip()]

    @property
    def live_credentials_ready(self) -> bool:
        return bool(self.polymarket_private_key and self.polymarket_deposit_wallet)


settings = Settings()

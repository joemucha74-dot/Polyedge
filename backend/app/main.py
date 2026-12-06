from datetime import datetime, timezone, timedelta
import secrets
import asyncio
from typing import Literal
from hashlib import sha256, pbkdf2_hmac
import json
import hmac
import uuid
import httpx
from fastapi import Depends, FastAPI, Header, HTTPException, Request
from fastapi.middleware.cors import CORSMiddleware
from sqlalchemy import select, text, func
from sqlalchemy.exc import IntegrityError
from sqlalchemy.orm import Session
from .config import settings
from .database import Base, engine, get_db
from .models import Market, MarketSnapshot, ModelVersion, Prediction, EvaluationRun, AgentControl, AgentEvent, AgentOrder, AgentWorkerState, AgentSignal, EventEvidence, VerifiedSettlement, VerifiedPredictionOutcome, PaperTrade, CustomerSubscription, CustomerApiKey, UsageEvent, CustomerIdentity, BillingWebhookEvent, BillingInvoice, AffiliateReferral, AffiliateCommission, CustomerAuthChallenge, CustomerSession, CustomerAuthAttempt, CustomerAuditEvent, Organization, OrganizationMembership, OrganizationInvitation, OrganizationWorkspace, OrganizationAuditEvent, TeamForecast, TeamForecastReview, TeamForecastDecision, utcnow
from .schemas import MarketIn, SnapshotIn, PredictionIn, OutcomeIn
from pydantic import BaseModel, Field, EmailStr, field_validator
from .research import bayesian_update, ensemble_summary, score_predictions, walk_forward_evaluation, adaptive_ensemble_policy
from .agent import TradeProposal, evaluate_proposal
from .market_intelligence import discover_markets, fetch_orderbook
from .execution import PolymarketExecutionAdapter, LiveExecutionUnavailable
from .event_intelligence import scan_and_verify_settlements, collect_external_evidence
from .quant_validation import build_validation_report
from .decision_intelligence import decision_candidate, resolve_entity, classify_event, evidence_consensus
from .institutional_intelligence import predictive_update, portfolio_risk, optimize_allocations, execution_gate
from .research_metrics import forecast_performance

app = FastAPI(title="PolyEdge Quant & Autonomous Agent API", version="25.1.0", description="PolyEdge institutional predictive intelligence, portfolio risk, decision optimization, forecast performance and governed execution preflight.")
app.add_middleware(CORSMiddleware, allow_origins=settings.allowed_origins, allow_credentials=False, allow_methods=["GET", "POST", "PUT", "PATCH", "DELETE", "OPTIONS"], allow_headers=["*"])

@app.middleware("http")
async def security_headers(request, call_next):
    response = await call_next(request)
    response.headers["X-Content-Type-Options"] = "nosniff"
    response.headers["Referrer-Policy"] = "strict-origin-when-cross-origin"
    response.headers["X-Frame-Options"] = "DENY"
    response.headers["Permissions-Policy"] = "camera=(), microphone=(), geolocation=()"
    response.headers["Cache-Control"] = "no-store" if "/customer/" in request.url.path else "no-cache"
    if settings.app_env.lower() == "production":
        response.headers["Strict-Transport-Security"] = "max-age=31536000; includeSubDomains"
    return response


_watchdog_task = None

async def _agent_watchdog_loop():
    """Disarm and attempt order cancellation when the dedicated worker stops heartbeating."""
    while True:
        await asyncio.sleep(10)
        try:
            with Session(engine) as db:
                control = db.get(AgentControl, "primary")
                worker = db.get(AgentWorkerState, "primary")
                if control is None or not control.armed:
                    continue
                stale_after = max(60, settings.agent_poll_seconds * 3)
                heartbeat = worker.heartbeat_at if worker else None
                age = (utcnow() - heartbeat.replace(tzinfo=timezone.utc) if heartbeat and heartbeat.tzinfo is None else utcnow() - heartbeat) if heartbeat else stale_after + 1
                if age.total_seconds() <= stale_after:
                    continue
                control.armed = False
                control.halted = True
                control.telemetry_valid = False
                control.halt_reason = "Autonomous worker heartbeat expired; trading disarmed by API watchdog"
                db.commit()
                db.add(AgentEvent(event_type="worker_heartbeat_risk_halt", severity="critical",
                    reason=control.halt_reason, payload={"heartbeat_age_seconds": age.total_seconds()}))
                db.commit()
                if settings.live_trading_enabled and settings.live_credentials_ready:
                    try:
                        adapter = PolymarketExecutionAdapter()
                        try: result = adapter.cancel_all()
                        finally: adapter.close()
                        db.add(AgentEvent(event_type="watchdog_cancel_attempt", severity="critical",
                            reason="Attempted to cancel resting orders after worker heartbeat expiry", payload=result))
                        db.commit()
                    except Exception as exc:
                        db.add(AgentEvent(event_type="watchdog_cancel_failed", severity="critical",
                            reason="Could not confirm resting-order cancellation after worker heartbeat expiry",
                            payload={"error": type(exc).__name__}))
                        db.commit()
        except Exception:
            # Watchdog errors must not terminate the loop; health remains fail-closed at arm time.
            continue

@app.on_event("startup")
async def startup():
    global _watchdog_task
    Base.metadata.create_all(bind=engine)
    with Session(engine) as db:
        seeds = [
            ("market-anchor@1.0.0", "Market anchor", "1.0.0", "Current market YES reference price"),
            ("momentum-drift@1.0.0", "Momentum drift", "1.0.0", "Exponentially weighted recent price changes with shrinkage"),
            ("mean-reversion@1.0.0", "Mean reversion", "1.0.0", "Recent price versus rolling history mean"),
            ("activity-adjusted@1.0.0", "Activity-adjusted", "1.0.0", "Volume and liquidity-conditioned momentum"),
            ("sports-event@2.0.0", "Sports event specialist template", "2.0.0", "Untrained feature template; requires validated historical outcomes"),
            ("political-event@2.0.0", "Political event specialist template", "2.0.0", "Untrained feature template; requires validated historical outcomes"),
            ("macro-release@2.0.0", "Macro release specialist template", "2.0.0", "Untrained feature template; requires validated historical outcomes"),
            ("crypto-event@2.0.0", "Crypto event specialist template", "2.0.0", "Untrained feature template; requires validated historical outcomes"),
            ("cultural-event@2.0.0", "Cultural event specialist template", "2.0.0", "Untrained feature template; requires validated historical outcomes"),
            ("generic-event@2.0.0", "Generic event specialist template", "2.0.0", "Untrained feature template; requires validated historical outcomes"),
        ]
        for mid, name, version, method in seeds:
            if db.get(ModelVersion, mid) is None:
                db.add(ModelVersion(id=mid, name=name, version=version, method=method, config={"status":"baseline-heuristic"}))
        if db.get(AgentControl, "primary") is None:
            db.add(AgentControl(id="primary", mode="live", armed=False, halted=True, halt_reason="Stage 16 live execution is locked until operator setup and telemetry validation."))
        db.commit()
    _watchdog_task = asyncio.create_task(_agent_watchdog_loop())

@app.on_event("shutdown")
async def shutdown():
    global _watchdog_task
    if _watchdog_task:
        _watchdog_task.cancel()
        try: await _watchdog_task
        except asyncio.CancelledError: pass

@app.get("/api/v1/health")
def health(db: Session = Depends(get_db)):
    try:
        db.execute(text("SELECT 1"))
        return {"status":"ok", "database":"connected", "api_version":"25.0.0"}
    except Exception as exc:
        raise HTTPException(503, detail=f"Database unavailable: {type(exc).__name__}")

@app.get("/api/v1/models")
def list_models(db: Session = Depends(get_db)):
    rows = db.scalars(select(ModelVersion).order_by(ModelVersion.created_at)).all()
    return [{"id":x.id,"name":x.name,"version":x.version,"method":x.method,"config":x.config,"created_at":x.created_at} for x in rows]

@app.post("/api/v1/markets")
def upsert_market(payload: MarketIn, db: Session = Depends(get_db)):
    row = db.get(Market, payload.id)
    if row is None:
        row = Market(id=payload.id, question=payload.question, condition_id=payload.condition_id, yes_token_id=payload.yes_token_id)
        db.add(row)
    else:
        row.question=payload.question; row.condition_id=payload.condition_id; row.yes_token_id=payload.yes_token_id; row.updated_at=utcnow()
    db.commit()
    return {"id":row.id,"question":row.question,"created":row.created_at}

@app.post("/api/v1/snapshots")
def create_snapshot(payload: SnapshotIn, db: Session = Depends(get_db)):
    if db.get(Market, payload.market_id) is None: raise HTTPException(404, "Market must be synced before snapshots")
    row=MarketSnapshot(**payload.model_dump())
    db.add(row); db.commit(); db.refresh(row)
    return {"id":row.id,"market_id":row.market_id,"observed_at":row.observed_at}

@app.post("/api/v1/predictions", status_code=201)
def create_prediction(payload: PredictionIn, db: Session = Depends(get_db)):
    if db.get(Market, payload.market_id) is None:
        db.add(Market(id=payload.market_id, question=payload.question)); db.flush()
    existing=db.get(Prediction, payload.id)
    canonical=payload.model_dump(mode="json", by_alias=True, exclude={"fingerprint"})
    digest=sha256(json.dumps(canonical, sort_keys=True, separators=(",",":"), ensure_ascii=False).encode()).hexdigest()
    if existing:
        if existing.content_hash != digest: raise HTTPException(409, "Prediction ID already exists with different content")
        return {"id":existing.id,"content_hash":existing.content_hash,"status":"already_persisted"}
    row=Prediction(id=payload.id, market_id=payload.market_id, question=payload.question, created_at=payload.created_at,
        prior=payload.prior, posterior=payload.posterior, ensemble=payload.ensemble, dispersion=payload.dispersion,
        input_snapshot=payload.input_snapshot, components=payload.models, evidence=payload.evidence,
        model_version_ids=payload.versions, outcome=payload.outcome, client_fingerprint=payload.fingerprint, content_hash=digest)
    db.add(row)
    try: db.commit()
    except IntegrityError:
        db.rollback(); raise HTTPException(409, "Prediction conflicts with an existing immutable record")
    return {"id":row.id,"content_hash":digest,"status":"persisted"}

@app.post("/api/v1/predictions/{prediction_id}/outcome")
def settle_prediction(prediction_id: str, payload: OutcomeIn, db: Session = Depends(get_db)):
    row=db.get(Prediction, prediction_id)
    if row is None: raise HTTPException(404, "Prediction not found")
    if row.outcome is not None:
        if row.outcome != payload.outcome: raise HTTPException(409, "Resolved outcomes are immutable")
        return {"id":row.id,"outcome":row.outcome,"status":"already_resolved"}
    row.outcome=payload.outcome; row.resolved_at=payload.resolved_at or utcnow(); db.commit()
    return {"id":row.id,"outcome":row.outcome,"resolved_at":row.resolved_at,"status":"resolved"}

@app.get("/api/v1/predictions")
def list_predictions(market_id: str | None = None, limit: int = 100, db: Session = Depends(get_db)):
    limit=max(1,min(limit,500)); stmt=select(Prediction).order_by(Prediction.created_at.desc()).limit(limit)
    if market_id: stmt=stmt.where(Prediction.market_id==market_id)
    rows=db.scalars(stmt).all()
    return [{"id":x.id,"market_id":x.market_id,"question":x.question,"created_at":x.created_at,"prior":x.prior,"posterior":x.posterior,"ensemble":x.ensemble,"dispersion":x.dispersion,"outcome":x.outcome,"resolved_at":x.resolved_at,"content_hash":x.content_hash,"models":x.components,"versions":x.model_version_ids} for x in rows]

@app.post("/api/v1/evaluations")
def run_evaluation(name: str = "resolved-records-summary", db: Session = Depends(get_db)):
    """Create a transparent summary on resolved records; not a substitute for walk-forward validation."""
    rows=db.scalars(select(Prediction).where(Prediction.outcome.is_not(None)).order_by(Prediction.created_at)).all()
    metrics=score_predictions([{"probability":x.ensemble,"outcome":x.outcome} for x in rows])
    versions=sorted({v for x in rows for v in (x.model_version_ids or [])})
    run=EvaluationRun(name=name,model_version_ids=versions,parameters={"cohort":"all-resolved","warning":"Descriptive resolved-record summary; not a leakage-safe walk-forward backtest."},metrics=metrics)
    db.add(run); db.commit(); db.refresh(run)
    return {"id":run.id,"name":run.name,"metrics":metrics,"model_version_ids":versions,"warning":run.parameters["warning"]}

from pydantic import BaseModel, Field, EmailStr, field_validator
from .research import bayesian_update, ensemble_summary

class BayesianUpdateIn(BaseModel):
    prior: float = Field(gt=0, lt=1)
    evidence: list[dict] = Field(default_factory=list)

class EnsembleIn(BaseModel):
    components: list[dict] = Field(min_length=1)

@app.post("/api/v1/research/bayesian-update")
def research_bayesian_update(payload: BayesianUpdateIn):
    try:
        return {"posterior": bayesian_update(payload.prior, payload.evidence), "method":"reliability-tempered-log-odds-likelihood-ratio"}
    except (KeyError, TypeError, ValueError) as exc:
        raise HTTPException(422, str(exc))

@app.post("/api/v1/research/ensemble-summary")
def research_ensemble_summary(payload: EnsembleIn):
    try:
        return ensemble_summary(payload.components)
    except (KeyError, TypeError, ValueError) as exc:
        raise HTTPException(422, str(exc))


@app.post("/api/v1/evaluations/walk-forward")
def run_walk_forward(min_train: int = 20, test_limit: int = 500, db: Session = Depends(get_db)):
    """Leakage-aware prequential calibration test over resolved prediction records."""
    min_train = max(10, min(int(min_train), 500))
    test_limit = max(1, min(int(test_limit), 2000))
    rows = db.scalars(select(Prediction).where(Prediction.outcome.is_not(None)).order_by(Prediction.created_at, Prediction.id)).all()
    payload = [{"id": x.id, "created_at": x.created_at, "resolved_at": x.resolved_at,
                "ensemble": x.ensemble, "components": x.components, "outcome": x.outcome} for x in rows]
    result = walk_forward_evaluation(payload, min_train=min_train, test_limit=test_limit)
    if result["status"] == "ok":
        versions = sorted({v for x in rows for v in (x.model_version_ids or [])})
        run = EvaluationRun(name="walk-forward-platt-calibration", model_version_ids=versions,
            parameters={"method": result["method"], "min_train": min_train, "test_limit": test_limit,
                        "leakage_policy": result["leakage_policy"], "cohort": "resolved-predictions"},
            metrics={k: result[k] for k in ("evaluated_n", "skipped_n", "raw", "calibrated", "raw_ece", "calibrated_ece", "component_comparison")})
        db.add(run); db.commit(); db.refresh(run)
        result["evaluation_id"] = run.id
    return result


@app.get("/api/v1/research/adaptive-ensemble")
def get_adaptive_ensemble(min_model_n: int = 10, window: int = 100, degradation_delta: float = 0.04, db: Session = Depends(get_db)):
    """Return a leakage-aware adaptive weighting recommendation from resolved records."""
    min_model_n = max(5, min(int(min_model_n), 500))
    window = max(10, min(int(window), 1000))
    degradation_delta = max(0.0, min(float(degradation_delta), 0.25))
    rows = db.scalars(select(Prediction).where(Prediction.outcome.is_not(None))
                      .order_by(Prediction.created_at, Prediction.id)).all()
    payload = [{"id": x.id, "created_at": x.created_at, "resolved_at": x.resolved_at,
                "outcome": x.outcome, "components": x.components, "input_snapshot": x.input_snapshot}
               for x in rows]
    result = adaptive_ensemble_policy(payload, min_model_n=min_model_n, window=window,
                                      degradation_delta=degradation_delta)
    if result["status"] == "ok":
        run = EvaluationRun(name="adaptive-ensemble-policy", model_version_ids=sorted(result["weights"].keys()),
            parameters={"method": result["policy"], "min_model_n": min_model_n,
                        "window": window, "degradation_delta": degradation_delta,
                        "as_of": result["as_of"], "safety": result["safety"]},
            metrics={"resolved_n": result["resolved_n"], "models": result["models"],
                     "weights": result["weights"], "regimes": result["regimes"]})
        db.add(run); db.commit(); db.refresh(run)
        result["evaluation_id"] = run.id
    return result


# ---------------- Stage 16: Autonomous agent & risk supervisor ----------------
class AgentArmIn(BaseModel):
    confirm_live: bool = False

class AgentPolicyIn(BaseModel):
    daily_loss_limit: float = Field(gt=0, le=100000)
    max_drawdown_pct: float = Field(gt=0, le=100)
    max_order_usd: float = Field(gt=0, le=10000)
    max_open_exposure_usd: float = Field(gt=0, le=100000)
    max_open_positions: int = Field(ge=1, le=100)
    min_edge: float = Field(gt=0, lt=0.5)
    max_spread: float = Field(gt=0, lt=0.5)
    max_data_age_seconds: int = Field(ge=1, le=3600)

class AgentDecisionIn(BaseModel):
    market_id: str = Field(min_length=1, max_length=160)
    token_id: str = Field(min_length=1, max_length=220)
    category: Literal["sports", "other"] = "other"
    side: Literal["BUY"] = "BUY"
    probability: float = Field(gt=0, lt=1)
    limit_price: float = Field(gt=0, lt=1)
    size_usd: float = Field(gt=0)
    spread: float = Field(ge=0)
    liquidity_usd: float = Field(ge=0)
    data_age_seconds: float = Field(ge=0)
    fee_rate: float = Field(ge=0, le=0.2, default=0)
    slippage_estimate: float = Field(ge=0, le=0.2, default=0)
    submit_live: bool = False

def require_agent_admin(x_polyedge_admin_key: str | None = Header(default=None)):
    expected = settings.agent_admin_key
    if not expected:
        raise HTTPException(503, "AGENT_ADMIN_KEY is not configured; operator controls are disabled")
    if not x_polyedge_admin_key or not secrets.compare_digest(x_polyedge_admin_key, expected):
        raise HTTPException(401, "Invalid operator credential")

def _agent_control(db: Session) -> AgentControl:
    row = db.get(AgentControl, "primary")
    if row is None:
        row = AgentControl(id="primary", mode="live", armed=False, halted=True, halt_reason="Not initialized")
        db.add(row); db.commit(); db.refresh(row)
    return row

def _agent_event(db: Session, event_type: str, reason: str, payload: dict | None = None, severity: str = "info"):
    db.add(AgentEvent(event_type=event_type, reason=reason, payload=payload or {}, severity=severity))
    db.commit()


# Stage 17: productized plans, API credentials and auditable usage metering.
MONETIZATION_PLANS = {
    "free": {"name":"Explorer", "price_usd":0, "monthly_requests":500, "features":["Dashboard access", "Basic market research", "Community support"]},
    "pro": {"name":"Pro Research", "price_usd":29, "monthly_requests":20000, "features":["Advanced research API", "Decision intelligence", "Verified settlement data", "Usage analytics"]},
    "desk": {"name":"Quant Desk", "price_usd":99, "monthly_requests":100000, "features":["Everything in Pro", "Higher API allowance", "Priority research workflows", "Team-ready account structure"]},
    "enterprise": {"name":"Enterprise", "price_usd":0, "monthly_requests":1000000, "features":["Custom limits", "Dedicated onboarding", "Contract pricing"]},
}

def _month_key():
    return utcnow().strftime("%Y-%m")

def _subscription_for(db: Session, customer_id: str):
    return db.scalars(select(CustomerSubscription).where(CustomerSubscription.customer_id==customer_id, CustomerSubscription.status.in_(["active","trialing"])).order_by(CustomerSubscription.created_at.desc())).first()

def _customer_auth(x_polyedge_api_key: str | None = Header(default=None), db: Session = Depends(get_db)):
    if not settings.public_api_enabled: raise HTTPException(503, "Customer API is temporarily disabled")
    if not x_polyedge_api_key: raise HTTPException(401, "Provide X-PolyEdge-API-Key")
    digest=sha256(x_polyedge_api_key.encode()).hexdigest()
    key=db.scalars(select(CustomerApiKey).where(CustomerApiKey.key_hash==digest, CustomerApiKey.active.is_(True))).first()
    if key is None: raise HTTPException(401, "Invalid or revoked API key")
    sub=_subscription_for(db,key.customer_id)
    if sub is None: raise HTTPException(402, "No active subscription")
    plan=MONETIZATION_PLANS.get(sub.plan_id)
    if plan is None: raise HTTPException(403, "Subscription plan is unavailable")
    used=db.scalar(select(func.coalesce(func.sum(UsageEvent.quantity),0)).where(UsageEvent.customer_id==key.customer_id,UsageEvent.period==_month_key())) or 0
    if used >= plan["monthly_requests"]: raise HTTPException(429, "Monthly API allowance exhausted")
    key.last_used_at=utcnow()
    db.add(UsageEvent(customer_id=key.customer_id,api_key_id=key.id,metric="api_request",quantity=1,period=_month_key()))
    db.commit()
    return {"customer_id":key.customer_id,"key_id":key.id,"plan_id":sub.plan_id,"plan":plan,"used":int(used)+1}

@app.get("/api/v1/monetization/plans")
def monetization_plans():
    return {"currency":"USD","billing_enabled":_billing_ready(),"billing_provider":settings.billing_provider,"plans":MONETIZATION_PLANS,"notice":"Displayed prices are product configuration, not a payment offer. Checkout is disabled until a payment provider and verified webhook are configured."}

class SubscriptionProvisionIn(BaseModel):
    customer_id: str = Field(min_length=2,max_length=120)
    email: str = Field(min_length=3,max_length=254)
    plan_id: str
    status: Literal["trialing","active","past_due","canceled"] = "trialing"

@app.post("/api/v1/monetization/admin/subscriptions")
def provision_subscription(payload: SubscriptionProvisionIn, _: None=Depends(require_agent_admin), db: Session=Depends(get_db)):
    if payload.plan_id not in MONETIZATION_PLANS: raise HTTPException(422,"Unknown plan")
    row=CustomerSubscription(id=secrets.token_urlsafe(18),customer_id=payload.customer_id,email=payload.email,plan_id=payload.plan_id,status=payload.status,billing_provider="manual")
    db.add(row); db.commit()
    return {"id":row.id,"customer_id":row.customer_id,"plan_id":row.plan_id,"status":row.status,"billing_provider":"manual","message":"Provisioned administratively; no payment was collected."}

class ApiKeyIssueIn(BaseModel):
    customer_id: str = Field(min_length=2,max_length=120)
    label: str = Field(default="Default",min_length=1,max_length=100)

@app.post("/api/v1/monetization/admin/api-keys")
def issue_customer_key(payload: ApiKeyIssueIn, _: None=Depends(require_agent_admin), db: Session=Depends(get_db)):
    if _subscription_for(db,payload.customer_id) is None: raise HTTPException(409,"Customer needs an active or trialing subscription first")
    raw="pe_live_"+secrets.token_urlsafe(32)
    row=CustomerApiKey(id=secrets.token_urlsafe(16),customer_id=payload.customer_id,key_prefix=raw[:14],key_hash=sha256(raw.encode()).hexdigest(),label=payload.label)
    db.add(row); db.commit()
    return {"id":row.id,"customer_id":row.customer_id,"api_key":raw,"warning":"Shown once. Store securely; only its SHA-256 hash is retained."}

@app.get("/api/v1/monetization/admin/usage")
def monetization_usage(_: None=Depends(require_agent_admin), db: Session=Depends(get_db)):
    rows=db.scalars(select(UsageEvent).where(UsageEvent.period==_month_key()).order_by(UsageEvent.created_at.desc()).limit(1000)).all()
    totals={}
    for x in rows: totals[x.customer_id]=totals.get(x.customer_id,0)+x.quantity
    return {"period":_month_key(),"customers":[{"customer_id":k,"requests":v,"plan_id":(_subscription_for(db,k).plan_id if _subscription_for(db,k) else None)} for k,v in totals.items()],"event_rows":len(rows)}

@app.get("/api/v1/customer/account")
def customer_account(auth=Depends(_customer_auth), db: Session=Depends(get_db)):
    sub=_subscription_for(db,auth["customer_id"])
    return {"customer_id":auth["customer_id"],"plan_id":auth["plan_id"],"plan":auth["plan"],"monthly_requests_used":auth["used"],"monthly_request_limit":auth["plan"]["monthly_requests"],"subscription_status":sub.status if sub else "inactive","period":_month_key()}

@app.get("/api/v1/customer/markets")
def customer_markets(auth=Depends(_customer_auth), db: Session=Depends(get_db)):
    rows=db.scalars(select(Market).order_by(Market.updated_at.desc()).limit(100)).all()
    return {"items":[{"id":x.id,"question":x.question,"updated_at":x.updated_at} for x in rows],"count":len(rows),"plan_id":auth["plan_id"]}

# Stage 18: self-service customer identity, API credentials and account workspace.
import base64
import re

SESSION_TTL_SECONDS = 60 * 60 * 12

def _b64e(raw: bytes) -> str:
    return base64.urlsafe_b64encode(raw).decode().rstrip("=")

def _b64d(value: str) -> bytes:
    return base64.urlsafe_b64decode(value + "=" * (-len(value) % 4))

def _password_hash(password: str, salt: bytes | None = None) -> str:
    salt = salt or secrets.token_bytes(16)
    digest = pbkdf2_hmac("sha256", password.encode(), salt, 310000)
    return f"pbkdf2_sha256$310000${_b64e(salt)}${_b64e(digest)}"

def _password_verify(password: str, encoded: str) -> bool:
    try:
        algorithm, rounds, salt, expected = encoded.split("$")
        if algorithm != "pbkdf2_sha256" or int(rounds) != 310000: return False
        actual = pbkdf2_hmac("sha256", password.encode(), _b64d(salt), int(rounds))
        return hmac.compare_digest(actual, _b64d(expected))
    except Exception:
        return False

def _session_secret() -> bytes:
    # Never use a predictable fallback in production.
    if settings.session_secret:
        return settings.session_secret.encode()
    if settings.app_env.lower() == "production":
        raise HTTPException(503, "SESSION_SECRET must be configured before customer sessions are enabled")
    return (settings.agent_admin_key or "polyedge-local-development-session-secret-change-me").encode()

def _issue_session(customer_id: str, email: str, db: Session, user_agent: str | None = None) -> str:
    now = datetime.now(timezone.utc)
    session_id = secrets.token_urlsafe(24)
    expires = now + timedelta(seconds=SESSION_TTL_SECONDS)
    db.add(CustomerSession(id=session_id, customer_id=customer_id, expires_at=expires, user_agent=(user_agent or "")[:300] or None))
    db.commit()
    payload = json.dumps({"sub": customer_id, "email": email, "sid": session_id, "iat": int(now.timestamp()), "exp": int(expires.timestamp())}, separators=(",", ":")).encode()
    body = _b64e(payload)
    sig = _b64e(hmac.new(_session_secret(), body.encode(), "sha256").digest())
    return body + "." + sig

def _session_identity(authorization: str | None, db: Session):
    if not authorization or not authorization.startswith("Bearer "):
        raise HTTPException(401, "Sign in required")
    try:
        body, signature = authorization[7:].split(".", 1)
        expected = _b64e(hmac.new(_session_secret(), body.encode(), "sha256").digest())
        if not hmac.compare_digest(signature, expected): raise ValueError("signature")
        claims = json.loads(_b64d(body))
        if int(claims["exp"]) < int(datetime.now(timezone.utc).timestamp()): raise ValueError("expired")
        session = db.get(CustomerSession, claims["sid"])
        if session is None or session.revoked_at is not None or session.expires_at.replace(tzinfo=timezone.utc) < datetime.now(timezone.utc): raise ValueError("revoked")
        identity = db.get(CustomerIdentity, claims["sub"])
        if identity is None or identity.disabled: raise ValueError("identity")
        session.last_seen_at = utcnow()
        db.commit()
        return identity
    except Exception:
        raise HTTPException(401, "Session is invalid, revoked or expired")

def _customer_session(authorization: str | None = Header(default=None), db: Session = Depends(get_db)):
    if not settings.customer_portal_enabled: raise HTTPException(503, "Customer portal is temporarily disabled")
    return _session_identity(authorization, db)

class CustomerRegisterIn(BaseModel):
    email: str = Field(min_length=5, max_length=254)
    password: str = Field(min_length=12, max_length=128)
    display_name: str = Field(min_length=1, max_length=120)
    @field_validator("email")
    @classmethod
    def normalize_email(cls, value):
        value = value.strip().lower()
        if not re.fullmatch(r"[^@\s]+@[^@\s]+\.[^@\s]+", value): raise ValueError("Enter a valid email address")
        return value

class CustomerLoginIn(BaseModel):
    email: str
    password: str

class CustomerKeyCreateIn(BaseModel):
    label: str = Field(min_length=1, max_length=100)

@app.post("/api/v1/customer/auth/register")
def customer_register(payload: CustomerRegisterIn, request: Request, db: Session = Depends(get_db)):
    if not settings.customer_portal_enabled: raise HTTPException(503, "Customer portal is disabled")
    if db.scalars(select(CustomerIdentity).where(CustomerIdentity.email == payload.email)).first():
        raise HTTPException(409, "An account with this email already exists")
    customer_id = "cus_" + secrets.token_urlsafe(18)
    identity = CustomerIdentity(id=customer_id, customer_id=customer_id, email=payload.email,
        password_hash=_password_hash(payload.password), display_name=payload.display_name.strip())
    db.add(identity)
    db.add(CustomerSubscription(id=secrets.token_urlsafe(18), customer_id=customer_id, email=payload.email,
        plan_id="free", status="active", billing_provider="manual"))
    try: db.commit()
    except IntegrityError:
        db.rollback(); raise HTTPException(409, "An account with this email already exists")
    return {"customer_id":customer_id,"email":identity.email,"display_name":identity.display_name,
        "access_token":_issue_session(customer_id, identity.email, db, request.headers.get("user-agent")),"token_type":"bearer",
        "api_key":None,
        "plan_id":"free","email_verified":False,"message":"Account created. Verify your email before issuing API credentials."}

@app.post("/api/v1/customer/auth/login")
def customer_login(payload: CustomerLoginIn, request: Request, db: Session = Depends(get_db)):
    email = payload.email.strip().lower()
    email_digest = sha256(email.encode()).hexdigest()
    since = datetime.now(timezone.utc) - timedelta(minutes=15)
    attempts = db.scalar(select(func.count()).select_from(CustomerAuthAttempt).where(CustomerAuthAttempt.email_hash == email_digest, CustomerAuthAttempt.succeeded.is_(False), CustomerAuthAttempt.attempted_at >= since)) or 0
    if attempts >= 10: raise HTTPException(429, "Too many sign-in attempts. Try again in 15 minutes.")
    identity = db.scalars(select(CustomerIdentity).where(CustomerIdentity.email == email)).first()
    valid = identity is not None and not identity.disabled and _password_verify(payload.password, identity.password_hash)
    db.add(CustomerAuthAttempt(email_hash=email_digest, succeeded=bool(valid)))
    if not valid:
        db.commit()
        raise HTTPException(401, "Email or password is incorrect")
    identity.last_login_at = utcnow()
    db.add(CustomerAuditEvent(customer_id=identity.customer_id, event_type="login", details={"method":"password"}))
    db.commit()
    return {"customer_id":identity.customer_id,"email":identity.email,"display_name":identity.display_name,
        "access_token":_issue_session(identity.customer_id, identity.email, db, request.headers.get("user-agent")),"token_type":"bearer","expires_in":SESSION_TTL_SECONDS}

@app.get("/api/v1/customer/portal")
def customer_portal(identity=Depends(_customer_session), db: Session=Depends(get_db)):
    sub = _subscription_for(db, identity.customer_id)
    plan_id = sub.plan_id if sub else "free"
    plan = MONETIZATION_PLANS.get(plan_id, MONETIZATION_PLANS["free"])
    used = int(db.scalar(select(func.coalesce(func.sum(UsageEvent.quantity),0)).where(UsageEvent.customer_id==identity.customer_id, UsageEvent.period==_month_key())) or 0)
    keys = db.scalars(select(CustomerApiKey).where(CustomerApiKey.customer_id==identity.customer_id).order_by(CustomerApiKey.created_at.desc())).all()
    invoices = db.scalars(select(BillingInvoice).where(BillingInvoice.customer_id==identity.customer_id).order_by(BillingInvoice.created_at.desc()).limit(20)).all()
    return {"profile":{"customer_id":identity.customer_id,"email":identity.email,"display_name":identity.display_name,"email_verified":identity.email_verified,"created_at":identity.created_at},
        "subscription":{"plan_id":plan_id,"plan":plan,"status":sub.status if sub else "inactive","provider":sub.billing_provider if sub else None,"period_end":sub.current_period_end if sub else None},
        "usage":{"period":_month_key(),"used":used,"limit":plan["monthly_requests"],"remaining":max(0,plan["monthly_requests"]-used),"percent":round(used/plan["monthly_requests"]*100,1) if plan["monthly_requests"] else 0},
        "api_keys":[{"id":k.id,"label":k.label,"prefix":k.key_prefix,"active":k.active,"created_at":k.created_at,"last_used_at":k.last_used_at} for k in keys],
        "invoices":[{"id":i.id,"reference":i.provider_reference,"amount":i.amount,"currency":i.currency,"status":i.status,"created_at":i.created_at,"paid_at":i.paid_at} for i in invoices]}

@app.post("/api/v1/customer/api-keys")
def customer_create_key(payload: CustomerKeyCreateIn, identity=Depends(_customer_session), db: Session=Depends(get_db)):
    if not identity.email_verified: raise HTTPException(403, "Verify your email before creating API keys")
    active_count = db.scalar(select(func.count()).select_from(CustomerApiKey).where(CustomerApiKey.customer_id==identity.customer_id, CustomerApiKey.active.is_(True))) or 0
    if active_count >= 10: raise HTTPException(409, "Maximum of 10 active API keys reached")
    if _subscription_for(db, identity.customer_id) is None: raise HTTPException(402, "An active subscription is required")
    raw = "pe_live_" + secrets.token_urlsafe(32)
    row = CustomerApiKey(id=secrets.token_urlsafe(16), customer_id=identity.customer_id, key_prefix=raw[:14], key_hash=sha256(raw.encode()).hexdigest(), label=payload.label.strip())
    db.add(row); db.commit()
    return {"id":row.id,"label":row.label,"api_key":raw,"warning":"Shown once only. Copy it now; only a hash is stored."}

@app.delete("/api/v1/customer/api-keys/{key_id}")
def customer_revoke_key(key_id: str, identity=Depends(_customer_session), db: Session=Depends(get_db)):
    row = db.get(CustomerApiKey, key_id)
    if row is None or row.customer_id != identity.customer_id: raise HTTPException(404, "API key not found")
    if not row.active: return {"revoked":True,"id":row.id}
    row.active = False; db.commit()
    return {"revoked":True,"id":row.id}

@app.get("/api/v1/customer/usage")
def customer_usage(identity=Depends(_customer_session), db: Session=Depends(get_db)):
    rows = db.scalars(select(UsageEvent).where(UsageEvent.customer_id==identity.customer_id, UsageEvent.period==_month_key()).order_by(UsageEvent.created_at.desc()).limit(500)).all()
    return {"period":_month_key(),"total":sum(x.quantity for x in rows),"events":[{"metric":x.metric,"quantity":x.quantity,"period":x.period,"created_at":x.created_at,"api_key_id":x.api_key_id} for x in rows]}

@app.patch("/api/v1/customer/profile")
def customer_update_profile(payload: dict, identity=Depends(_customer_session), db: Session=Depends(get_db)):
    if set(payload) - {"display_name"}: raise HTTPException(422, "Only display_name can be updated here")
    name = str(payload.get("display_name", "")).strip()
    if not name or len(name) > 120: raise HTTPException(422, "Display name must contain 1–120 characters")
    identity.display_name = name; db.commit()
    return {"display_name":identity.display_name}


# Stage 17B: provider-backed hosted checkout and auditable billing lifecycle.
def _billing_plan_map():
    try: return json.loads(settings.billing_payment_plans_json or "{}")
    except Exception: return {}

def _billing_ready():
    plans=_billing_plan_map()
    recurring_ready=all(str(plans.get(pid, "")).isdigit() and _plan_amount(pid) is not None for pid in ("pro", "desk"))
    return bool(settings.monetization_enabled and settings.billing_provider == "flutterwave" and settings.billing_secret_key and settings.billing_webhook_secret and recurring_ready)

def _plan_amount(plan_id: str):
    plan = MONETIZATION_PLANS.get(plan_id)
    if not plan or plan_id in ("free", "enterprise"): return None
    try: configured=json.loads(settings.billing_prices_json or "{}")
    except Exception: configured={}
    currency=settings.billing_currency.upper()
    if plan_id in configured and currency in configured[plan_id]:
        return float(configured[plan_id][currency])
    # The public catalogue is USD-priced; never silently reinterpret USD as another currency.
    if currency != "USD": return None
    return float(plan["price_usd"])

async def _flutterwave_create_checkout(payload: dict):
    async with httpx.AsyncClient(timeout=20) as client:
        response = await client.post("https://api.flutterwave.com/v3/payments", headers={"Authorization": f"Bearer {settings.billing_secret_key}", "Content-Type":"application/json"}, json=payload)
        response.raise_for_status()
        data = response.json()
    if data.get("status") != "success" or not data.get("data", {}).get("link"):
        raise HTTPException(502, "Payment provider did not return a checkout URL")
    return data["data"]["link"]

async def _flutterwave_verify_transaction(transaction_id: str):
    async with httpx.AsyncClient(timeout=20) as client:
        response = await client.get(f"https://api.flutterwave.com/v3/transactions/{transaction_id}/verify", headers={"Authorization": f"Bearer {settings.billing_secret_key}"})
        response.raise_for_status()
        data=response.json()
    if data.get("status") != "success": return None
    return data.get("data")

class CheckoutIn(BaseModel):
    customer_id: str = Field(min_length=2, max_length=120)
    email: str = Field(min_length=3, max_length=254)
    plan_id: Literal["pro", "desk"]
    affiliate_code: str | None = Field(default=None, max_length=60)

@app.post("/api/v1/billing/checkout")
async def create_billing_checkout(payload: CheckoutIn, db: Session=Depends(get_db)):
    if not _billing_ready(): raise HTTPException(503, "Hosted checkout is disabled until Flutterwave credentials and webhook secret are configured")
    amount=_plan_amount(payload.plan_id)
    if amount is None: raise HTTPException(422, "Selected plan is not purchasable")
    reference=f"pe_{uuid.uuid4().hex}"
    plan_codes=_billing_plan_map()
    if not str(plan_codes.get(payload.plan_id, "")).isdigit(): raise HTTPException(503,"A numeric Flutterwave recurring payment plan ID is not configured for this tier; checkout remains disabled")
    provider_payload={"tx_ref":reference,"amount":amount,"currency":settings.billing_currency.upper(),"redirect_url":settings.billing_success_url,"customer":{"email":payload.email},"meta":{"customer_id":payload.customer_id,"plan_id":payload.plan_id},"customizations":{"title":"PolyEdge subscription","description":f"{MONETIZATION_PLANS[payload.plan_id]['name']} monthly subscription"},"payment_plan":int(plan_codes[payload.plan_id])}
    try: link=await _flutterwave_create_checkout(provider_payload)
    except httpx.HTTPError as exc: raise HTTPException(502, f"Payment provider unavailable: {type(exc).__name__}")
    # Pending intent is persisted before redirect; webhook is the only activation path.
    intent=BillingWebhookEvent(id=f"checkout:{reference}",provider="flutterwave",event_type="checkout.created",payload_hash=sha256(json.dumps(provider_payload,sort_keys=True).encode()).hexdigest(),processed=False)
    db.add(intent)
    if payload.affiliate_code:
        existing=db.scalars(select(AffiliateReferral).where(AffiliateReferral.customer_id==payload.customer_id)).first()
        if not existing: db.add(AffiliateReferral(id=secrets.token_urlsafe(16),affiliate_code=payload.affiliate_code,customer_id=payload.customer_id))
    db.commit()
    return {"checkout_url":link,"reference":reference,"provider":"flutterwave","status":"pending","message":"Subscription activates only after a signature-verified webhook and server-side transaction verification."}

@app.post("/api/v1/billing/webhooks/flutterwave")
async def flutterwave_webhook(payload: dict, verif_hash: str | None=Header(default=None, alias="verif-hash"), db: Session=Depends(get_db)):
    if not _billing_ready(): raise HTTPException(503,"Billing webhook is not configured")
    if not verif_hash or not hmac.compare_digest(verif_hash, settings.billing_webhook_secret): raise HTTPException(401,"Invalid webhook signature")
    event_type=str(payload.get("event") or "unknown")
    data=payload.get("data") or {}
    tx_id=str(data.get("id") or "")
    tx_ref=str(data.get("tx_ref") or "")
    event_id=str(payload.get("id") or (f"{event_type}:{tx_id}" if tx_id else ""))
    if not event_id: raise HTTPException(400,"Webhook event identifier is missing")
    digest=sha256(json.dumps(payload,sort_keys=True,default=str).encode()).hexdigest()
    prior=db.get(BillingWebhookEvent,event_id)
    if prior and prior.processed: return {"received":True,"duplicate":True}
    if prior is None:
        prior=BillingWebhookEvent(id=event_id,provider="flutterwave",event_type=event_type,payload_hash=digest,processed=False); db.add(prior); db.commit()
    if event_type in ("subscription.cancelled", "subscription.canceled"):
        customer_email=str((data.get("customer") or {}).get("customer_email") or (data.get("customer") or {}).get("email") or "")
        provider_sub_id=str(data.get("id") or "")
        sub=db.scalars(select(CustomerSubscription).where(CustomerSubscription.billing_provider=="flutterwave",CustomerSubscription.email==customer_email,CustomerSubscription.status.in_(["active","past_due"]))).first() if customer_email else None
        if sub:
            sub.status="canceled"
            if provider_sub_id.isdigit(): sub.provider_subscription_id=provider_sub_id
        prior.processed=True; prior.processed_at=utcnow(); db.commit()
        return {"received":True,"processed":True,"subscription_status":"canceled" if sub else "unmatched"}
    if event_type != "charge.completed" or not tx_id or not tx_ref:
        prior.processed=True; prior.processed_at=utcnow(); db.commit(); return {"received":True,"processed":False,"reason":"Non-success or unsupported event acknowledged"}
    try: verified=await _flutterwave_verify_transaction(tx_id)
    except httpx.HTTPError as exc: raise HTTPException(502,f"Transaction verification unavailable: {type(exc).__name__}")
    if not verified or str(verified.get("tx_ref"))!=tx_ref:
        prior.error="Provider verification did not confirm a matching transaction"; db.commit(); raise HTTPException(400,"Transaction verification failed")
    meta=verified.get("meta") or {}
    if verified.get("status") != "successful":
        failed_customer=str(meta.get("customer_id") or "")
        failed_plan=str(meta.get("plan_id") or "")
        if failed_customer and failed_plan in MONETIZATION_PLANS:
            failed_sub=db.scalars(select(CustomerSubscription).where(CustomerSubscription.customer_id==failed_customer,CustomerSubscription.plan_id==failed_plan,CustomerSubscription.status=="active")).first()
            if failed_sub: failed_sub.status="past_due"
        prior.processed=True; prior.processed_at=utcnow(); prior.error="Verified provider transaction was not successful; no access granted"; db.commit()
        return {"received":True,"processed":True,"payment_status":"failed","subscription_status":"past_due" if failed_customer else "unchanged"}
    # Checkout metadata is returned by the provider verification endpoint.
    meta=verified.get("meta") or {}
    customer_id=str(meta.get("customer_id") or verified.get("customer",{}).get("name") or "")
    plan_id=str(meta.get("plan_id") or "")
    email=str((verified.get("customer") or {}).get("email") or "")
    if not customer_id or plan_id not in MONETIZATION_PLANS:
        prior.error="Verified transaction lacks PolyEdge customer/plan metadata"; db.commit(); raise HTTPException(422,"Checkout metadata is incomplete; subscription not activated")
    expected_amount=_plan_amount(plan_id)
    verified_amount=float(verified.get("amount") or 0)
    verified_currency=str(verified.get("currency") or "").upper()
    if expected_amount is None or abs(verified_amount-expected_amount)>0.0001 or verified_currency != settings.billing_currency.upper():
        prior.error="Verified transaction amount or currency does not match the configured plan"; db.commit(); raise HTTPException(400,"Payment amount or currency mismatch; subscription not activated")
    existing_invoice=db.scalars(select(BillingInvoice).where(BillingInvoice.provider_reference==tx_ref)).first()
    if existing_invoice:
        prior.processed=True; prior.processed_at=utcnow(); db.commit(); return {"received":True,"duplicate":True}
    sub=db.scalars(select(CustomerSubscription).where(CustomerSubscription.customer_id==customer_id,CustomerSubscription.billing_provider=="flutterwave",CustomerSubscription.plan_id==plan_id,CustomerSubscription.status.in_(["active","past_due"]))).first()
    if sub is None:
        stable_sub_id=str(verified.get("subscription_id") or f"flw-sub:{customer_id}:{plan_id}")
        sub=CustomerSubscription(id=secrets.token_urlsafe(18),customer_id=customer_id,email=email,plan_id=plan_id,status="active",billing_provider="flutterwave",provider_customer_id=str((verified.get("customer") or {}).get("id") or ""),provider_subscription_id=stable_sub_id,current_period_start=utcnow(),current_period_end=utcnow())
    else:
        sub.status="active"; sub.current_period_start=utcnow()
    db.add(sub)
    from calendar import monthrange
    now=utcnow(); next_month=now.month+1; year=now.year+(1 if next_month==13 else 0); month=1 if next_month==13 else next_month
    sub.current_period_end=now.replace(year=year,month=month,day=min(now.day,monthrange(year,month)[1]))
    invoice=BillingInvoice(id=secrets.token_urlsafe(16),customer_id=customer_id,subscription_id=sub.id,provider="flutterwave",provider_reference=tx_ref,amount=float(verified.get("amount") or 0),currency=str(verified.get("currency") or settings.billing_currency).upper(),status="paid",description=f"PolyEdge {plan_id} subscription",paid_at=utcnow())
    db.add(invoice); db.flush()
    referral=db.scalars(select(AffiliateReferral).where(AffiliateReferral.customer_id==customer_id)).first()
    if referral:
        rate=min(max(float(settings.affiliate_commission_rate),0),0.5)
        db.add(AffiliateCommission(id=secrets.token_urlsafe(16),affiliate_code=referral.affiliate_code,customer_id=customer_id,invoice_id=invoice.id,amount=invoice.amount*rate,currency=invoice.currency,status="pending"))
    prior.processed=True; prior.processed_at=utcnow(); db.commit()
    return {"received":True,"processed":True,"subscription_status":"active","invoice_id":invoice.id}

@app.get("/api/v1/customer/billing/invoices")
def customer_invoices(auth=Depends(_customer_auth),db: Session=Depends(get_db)):
    rows=db.scalars(select(BillingInvoice).where(BillingInvoice.customer_id==auth["customer_id"]).order_by(BillingInvoice.created_at.desc()).limit(100)).all()
    return {"items":[{"id":x.id,"amount":x.amount,"currency":x.currency,"status":x.status,"description":x.description,"paid_at":x.paid_at,"created_at":x.created_at} for x in rows]}

@app.post("/api/v1/customer/billing/cancel")
async def cancel_customer_subscription(auth=Depends(_customer_auth),db: Session=Depends(get_db)):
    sub=_subscription_for(db,auth["customer_id"])
    if sub is None: raise HTTPException(404,"No active subscription found")
    if sub.billing_provider != "flutterwave" or not _billing_ready(): raise HTTPException(409,"This subscription must be cancelled by the billing administrator")
    provider_id=sub.provider_subscription_id or ""
    if not provider_id.isdigit():
        # Resolve the provider-side subscription ID by customer email and configured plan ID.
        plan_code=_billing_plan_map().get(sub.plan_id)
        if not plan_code: raise HTTPException(409,"Flutterwave recurring plan ID is not configured; cancel it from the provider dashboard")
        async with httpx.AsyncClient(timeout=20) as client:
            response=await client.get("https://api.flutterwave.com/v3/subscriptions",params={"email":sub.email,"plan":plan_code,"status":"active"},headers={"Authorization":f"Bearer {settings.billing_secret_key}"})
            response.raise_for_status(); result=response.json()
        candidates=result.get("data") or []
        match=next((x for x in candidates if (x.get("customer") or {}).get("customer_email")==sub.email and str(x.get("plan"))==str(plan_code)),None)
        if not match: raise HTTPException(404,"Active provider subscription could not be resolved")
        provider_id=str(match.get("id") or "")
    try:
        async with httpx.AsyncClient(timeout=20) as client:
            response=await client.put(f"https://api.flutterwave.com/v3/subscriptions/{provider_id}/cancel",headers={"Authorization":f"Bearer {settings.billing_secret_key}","Content-Type":"application/json"})
            response.raise_for_status(); result=response.json()
    except httpx.HTTPError as exc: raise HTTPException(502,f"Provider cancellation failed: {type(exc).__name__}")
    if result.get("status")!="success": raise HTTPException(502,"Provider did not confirm subscription cancellation")
    sub.status="canceled"; sub.provider_subscription_id=provider_id; sub.updated_at=utcnow(); db.commit()
    return {"subscription_status":"canceled","provider":"flutterwave","message":"Provider confirmed cancellation; access ends immediately in this version."}

@app.get("/api/v1/monetization/admin/revenue")
def billing_revenue(_: None=Depends(require_agent_admin),db: Session=Depends(get_db)):
    invoices=db.scalars(select(BillingInvoice).where(BillingInvoice.status=="paid")).all()
    commissions=db.scalars(select(AffiliateCommission)).all()
    active=db.scalar(select(func.count(CustomerSubscription.id)).where(CustomerSubscription.status=="active")) or 0
    revenue={}
    for inv in invoices: revenue[inv.currency]=revenue.get(inv.currency,0)+inv.amount
    return {"active_subscriptions":active,"paid_invoices":len(invoices),"gross_revenue_by_currency":revenue,"pending_affiliate_commissions":sum(x.amount for x in commissions if x.status=="pending"),"note":"MRR is not inferred across mixed currencies or one-off payments; this report shows collected invoice totals."}

class AffiliateIn(BaseModel):
    affiliate_code: str = Field(min_length=3,max_length=60)
    customer_id: str = Field(min_length=2,max_length=120)

@app.post("/api/v1/monetization/admin/affiliate-referrals")
def create_affiliate_referral(payload: AffiliateIn,_: None=Depends(require_agent_admin),db: Session=Depends(get_db)):
    if db.scalars(select(AffiliateReferral).where(AffiliateReferral.customer_id==payload.customer_id)).first(): raise HTTPException(409,"Customer already has a referral attribution")
    row=AffiliateReferral(id=secrets.token_urlsafe(16),affiliate_code=payload.affiliate_code,customer_id=payload.customer_id); db.add(row); db.commit()
    return {"id":row.id,"affiliate_code":row.affiliate_code,"customer_id":row.customer_id}

def _agent_status(row: AgentControl) -> dict:
    return {"mode": row.mode, "armed": row.armed, "halted": row.halted, "halt_reason": row.halt_reason,
        "telemetry_valid": row.telemetry_valid, "daily_loss_usd": row.daily_loss_usd, "drawdown_pct": row.drawdown_pct,
        "open_exposure_usd": row.open_exposure_usd, "open_positions": row.open_positions,
        "policy": {"daily_loss_limit": row.daily_loss_limit, "max_drawdown_pct": row.max_drawdown_pct,
            "max_order_usd": row.max_order_usd, "max_open_exposure_usd": row.max_open_exposure_usd,
            "max_open_positions": row.max_open_positions, "min_edge": row.min_edge,
            "max_spread": row.max_spread, "max_data_age_seconds": row.max_data_age_seconds},
        "live_execution_configured": settings.live_trading_enabled and settings.live_credentials_ready,
        "auto_execution_configured": settings.agent_auto_execution_enabled,
        "operator_key_configured": bool(settings.agent_admin_key),
        "execution_note": "The persistent worker must be healthy and account reconciliation current. Automatic live orders additionally require AGENT_AUTO_EXECUTION_ENABLED=true."}

@app.get("/api/v1/agent/status")
def agent_status(db: Session = Depends(get_db)):
    return _agent_status(_agent_control(db))

@app.get("/api/v1/agent/markets")
async def agent_markets(category: Literal["all", "sports", "other"] = "all", limit: int = 100, offset: int = 0):
    try:
        return await discover_markets(limit=limit, offset=offset, category=category)
    except Exception as exc:
        raise HTTPException(502, f"Polymarket market discovery unavailable: {type(exc).__name__}")

@app.put("/api/v1/agent/policy", dependencies=[Depends(require_agent_admin)])
def update_agent_policy(payload: AgentPolicyIn, db: Session = Depends(get_db)):
    row = _agent_control(db)
    if row.armed:
        raise HTTPException(409, "Disarm the agent before changing its risk policy")
    for key, value in payload.model_dump().items(): setattr(row, key, value)
    db.commit(); db.refresh(row)
    _agent_event(db, "policy_updated", "Operator updated risk policy", payload.model_dump())
    return _agent_status(row)

@app.post("/api/v1/agent/telemetry")
def update_agent_telemetry():
    raise HTTPException(410, "Stage 16B disables client-supplied telemetry. The dedicated authenticated worker is the only source of account reconciliation.")

@app.post("/api/v1/agent/arm", dependencies=[Depends(require_agent_admin)])
def arm_agent(payload: AgentArmIn, db: Session = Depends(get_db)):
    row = _agent_control(db)
    if not payload.confirm_live:
        raise HTTPException(400, "Explicit confirm_live=true is required")
    if not settings.live_trading_enabled or not settings.live_credentials_ready or not settings.agent_auto_execution_enabled:
        raise HTTPException(423, "Live execution is locked. Configure LIVE_TRADING_ENABLED, AGENT_AUTO_EXECUTION_ENABLED and server-side Polymarket credentials first.")
    recent_predictions = db.scalars(select(Prediction).where(Prediction.outcome.is_(None))
                                    .order_by(Prediction.created_at.desc()).limit(1000)).all()
    validated_forecast_available = any(
        (x.input_snapshot or {}).get("source") == "stage16c_autonomous"
        and (x.input_snapshot or {}).get("model_validation_ready") is True
        and (x.input_snapshot or {}).get("execution_eligible") is True
        for x in recent_predictions
    )
    if not validated_forecast_available:
        raise HTTPException(423, f"No model-validated autonomous forecast is available. Each of the four components needs at least {settings.agent_forecast_min_resolved_n} Gamma-verified resolved outcomes plus a prior comparison cohort, with no component degradation, plus market-history warm-up.")
    worker = db.get(AgentWorkerState, "primary")
    if not row.telemetry_valid or worker is None or worker.status != "running" or worker.last_cycle_at is None:
        raise HTTPException(423, "A successful authenticated worker reconciliation is required before arming")
    age = (utcnow() - worker.last_cycle_at.replace(tzinfo=timezone.utc) if worker.last_cycle_at.tzinfo is None else utcnow() - worker.last_cycle_at).total_seconds()
    if age > max(60, settings.agent_poll_seconds * 3):
        raise HTTPException(423, "Worker reconciliation is stale; wait for a fresh successful cycle")
    if row.daily_loss_usd >= row.daily_loss_limit or row.drawdown_pct >= row.max_drawdown_pct:
        raise HTTPException(423, "Current risk telemetry already breaches the configured limits")
    row.armed = True; row.halted = False; row.halt_reason = None; row.mode = "live"
    db.commit(); db.refresh(row)
    _agent_event(db, "agent_armed", "Operator explicitly armed live trading", severity="warning")
    return _agent_status(row)

@app.post("/api/v1/agent/stop", dependencies=[Depends(require_agent_admin)])
def stop_agent(reason: str = "Manual emergency stop", cancel_open_orders: bool = True, db: Session = Depends(get_db)):
    row = _agent_control(db)
    row.armed = False; row.halted = True; row.halt_reason = reason[:500]
    db.commit()
    cancellation = {"attempted": False, "status": "not_requested"}
    if cancel_open_orders and settings.live_trading_enabled and settings.live_credentials_ready:
        try:
            adapter = PolymarketExecutionAdapter()
            try:
                cancellation = {"attempted": True, "result": adapter.cancel_all()}
            finally:
                adapter.close()
        except Exception as exc:
            cancellation = {"attempted": True, "status": "failed", "error": type(exc).__name__}
    _agent_event(db, "emergency_stop", reason, cancellation, "critical")
    return {"status": "halted", "cancellation": cancellation, **_agent_status(row)}

@app.post("/api/v1/agent/decision", dependencies=[Depends(require_agent_admin)])
def agent_decision(payload: AgentDecisionIn, db: Session = Depends(get_db)):
    row = _agent_control(db)
    proposal = TradeProposal(**payload.model_dump(exclude={"submit_live"}))
    policy = {k: getattr(row, k) for k in ("daily_loss_limit", "max_drawdown_pct", "max_order_usd",
        "max_open_exposure_usd", "max_open_positions", "min_edge", "max_spread", "max_data_age_seconds")}
    # Hard stop conditions latch the agent off; they are not merely per-order rejections.
    stop_reasons = []
    if row.daily_loss_usd >= row.daily_loss_limit: stop_reasons.append("daily_loss_limit_reached")
    if row.drawdown_pct >= row.max_drawdown_pct: stop_reasons.append("maximum_drawdown_reached")
    if payload.data_age_seconds > row.max_data_age_seconds: stop_reasons.append("stale_market_data")
    if not row.telemetry_valid: stop_reasons.append("account_reconciliation_unverified")
    if stop_reasons:
        row.armed = False; row.halted = True; row.halt_reason = ", ".join(stop_reasons)
        db.commit()
        _agent_event(db, "automatic_risk_halt", row.halt_reason, {"market_id": payload.market_id}, "critical")
    state = {"halted": row.halted, "armed": row.armed, "daily_loss_usd": row.daily_loss_usd,
        "drawdown_pct": row.drawdown_pct, "open_exposure_usd": row.open_exposure_usd,
        "open_positions": row.open_positions, "data_feed_healthy": payload.data_age_seconds <= row.max_data_age_seconds,
        "account_reconciled": row.telemetry_valid}
    decision = evaluate_proposal(proposal, policy, state)
    if not decision["approved"]:
        _agent_event(db, "trade_rejected", "Risk supervisor rejected proposal", decision, "warning")
        return {"status": "rejected", **decision}
    if not payload.submit_live:
        _agent_event(db, "trade_approved_not_submitted", "Risk checks passed; operator requested analysis only", decision)
        return {"status": "approved_not_submitted", **decision}
    if payload.submit_live:
        raise HTTPException(410, "Direct API order submission is disabled in Stage 16B. Live orders can only be submitted by the persistent worker after its own authenticated market and account reconciliation.")
    return {"status": "approved_not_submitted", **decision}

@app.get("/api/v1/agent/events", dependencies=[Depends(require_agent_admin)])
def agent_events(limit: int = 100, db: Session = Depends(get_db)):
    rows = db.query(AgentEvent).order_by(AgentEvent.created_at.desc()).limit(max(1, min(limit, 500))).all()
    return [{"id": x.id, "event_type": x.event_type, "severity": x.severity, "reason": x.reason, "payload": x.payload, "created_at": x.created_at} for x in rows]


@app.get("/api/v1/agent/opportunities", dependencies=[Depends(require_agent_admin)])
async def agent_opportunities(limit: int = 30, db: Session = Depends(get_db)):
    """Screen persisted PolyEdge forecasts against current public CLOB top-of-book data."""
    limit = max(1, min(int(limit), 100))
    forecasts = db.scalars(select(Prediction).order_by(Prediction.created_at.desc()).limit(limit)).all()
    try:
        discovered = await discover_markets(limit=100, category="all")
        category_by_id = {m["market_id"]: m["category"] for m in discovered["markets"]}
    except Exception:
        category_by_id = {}
    output = []
    for forecast in forecasts:
        market = db.get(Market, forecast.market_id)
        if market is None or not market.yes_token_id:
            continue
        try:
            book = await fetch_orderbook(market.yes_token_id)
        except Exception:
            continue
        if not book.get("available"):
            continue
        edge = float(forecast.ensemble) - float(book["best_ask"])
        output.append({"market_id": forecast.market_id, "question": forecast.question,
            "token_id": market.yes_token_id, "category": category_by_id.get(forecast.market_id, "other"), "model_probability": forecast.ensemble,
            "best_bid": book["best_bid"], "best_ask": book["best_ask"], "spread": book["spread"],
            "net_edge_before_fees": edge, "depth_imbalance": book["depth_imbalance"],
            "ask_depth_usd": book["ask_depth_usd"], "observed_at": book["observed_at"],
            "forecast_created_at": forecast.created_at})
    output.sort(key=lambda x: x["net_edge_before_fees"], reverse=True)
    return {"count": len(output), "opportunities": output,
            "warning": "Screening only. Net edge shown is before fees and estimated slippage; a risk-approved order is not guaranteed to fill or profit."}



@app.get("/api/v1/agent/forecast-status")
def agent_forecast_status(db: Session = Depends(get_db)):
    """Aggregate coverage of the native Stage 16C autonomous forecast pipeline."""
    rows = db.scalars(select(Prediction).order_by(Prediction.created_at.desc()).limit(10000)).all()
    generated = [x for x in rows if (x.input_snapshot or {}).get("source") == "stage16c_autonomous"]
    ready = [x for x in generated if (x.input_snapshot or {}).get("execution_eligible") is True]
    warming = [x for x in generated if (x.input_snapshot or {}).get("forecast_quality") == "warming_up"]
    validation_blocked = [x for x in generated if (x.input_snapshot or {}).get("forecast_quality") != "warming_up" and not (x.input_snapshot or {}).get("execution_eligible")]
    latest = generated[0].created_at if generated else None
    return {
        "engine": "polyedge-four-component-baseline@1.0.0",
        "count_scope": "latest_10000_prediction_records",
        "truncated": len(rows) == 10000,
        "validation_gate": {"minimum_market_snapshots": settings.agent_forecast_min_history,
                            "minimum_resolved_per_component": settings.agent_forecast_min_resolved_n,
                            "minimum_prior_comparison_cohort": max(5, settings.agent_forecast_min_resolved_n // 2)},
        "generated_forecasts": len(generated),
        "unique_markets": len({x.market_id for x in generated}),
        "execution_eligible": len(ready),
        "warming_up": len(warming),
        "validation_blocked": len(validation_blocked),
        "latest_generated_at": latest,
        "market_categories": {category: sum(1 for x in generated if (x.input_snapshot or {}).get("category") == category)
                              for category in ("sports", "other")},
        "limitations": ["Baseline forecasts are derived from market prices and their history, not independent event research.",
                        "A forecast marked execution_eligible is only eligible for further risk checks; it is not an order approval.",
                        "Live execution eligibility requires the configured resolved-outcome sample plus a prior comparison cohort for every component; recorded labels are not independently verified by this endpoint."],
    }

@app.get("/api/v1/agent/intelligence-status")
def agent_intelligence_status(db: Session = Depends(get_db)):
    evidence_count = db.query(EventEvidence).count()
    linked_count = db.query(EventEvidence).filter(EventEvidence.market_id.is_not(None)).count()
    settlement_count = db.query(VerifiedSettlement).count()
    verified_outcomes = db.query(VerifiedPredictionOutcome).count()
    latest_evidence = db.scalar(select(EventEvidence).order_by(EventEvidence.retrieved_at.desc()).limit(1))
    latest_settlement = db.scalar(select(VerifiedSettlement).order_by(VerifiedSettlement.verified_at.desc()).limit(1))
    sources = db.query(EventEvidence.source_id).distinct().all()
    return {
        "stage": "16E",
        "evidence_records": evidence_count,
        "market_linked_evidence": linked_count,
        "unlinked_evidence": evidence_count - linked_count,
        "verified_settlements": settlement_count,
        "verified_prediction_outcomes": verified_outcomes,
        "active_sources": sorted(x[0] for x in sources),
        "latest_evidence_at": latest_evidence.retrieved_at if latest_evidence else None,
        "latest_verified_settlement_at": latest_settlement.verified_at if latest_settlement else None,
        "adapters": {"polymarket_gamma_settlement": "enabled", "fred": bool(settings.fred_api_key),
                     "the_odds_api": bool(settings.the_odds_api_key),
                     "rss": bool(settings.agent_rss_feeds_json and settings.agent_rss_feeds_json != "[]")},
        "policy": {"settlement_authority": "Polymarket Gamma API only",
                   "settlement_rule": "closed + explicit resolved status + binary YES/NO one-hot outcome prices",
                   "evidence_policy": "Context only; no automatic probability adjustment or live-order authorization",
                   "calibration_policy": "Only predictions linked to immutable VerifiedSettlement records enter validation; one earliest pre-resolution forecast per market",
                   "stage16e": "chronological holdout diagnostics; Platt calibration train-fit only and diagnostic-only"},
    }


@app.get("/api/v1/agent/evidence", dependencies=[Depends(require_agent_admin)])
def agent_evidence(limit: int = 100, market_id: str | None = None, db: Session = Depends(get_db)):
    stmt = select(EventEvidence).order_by(EventEvidence.retrieved_at.desc()).limit(max(1, min(limit, 500)))
    if market_id: stmt = stmt.where(EventEvidence.market_id == market_id)
    rows = db.scalars(stmt).all()
    return [{"id": x.id, "market_id": x.market_id, "source_id": x.source_id,
        "publisher": x.publisher, "source_url": x.source_url, "title": x.title,
        "summary": x.summary, "evidence_type": x.evidence_type,
        "credibility_score": x.credibility_score, "relevance_score": x.relevance_score,
        "published_at": x.published_at, "retrieved_at": x.retrieved_at,
        "content_hash": x.content_hash} for x in rows]


@app.get("/api/v1/agent/settlements", dependencies=[Depends(require_agent_admin)])
def agent_settlements(limit: int = 100, db: Session = Depends(get_db)):
    rows = db.scalars(select(VerifiedSettlement).order_by(VerifiedSettlement.verified_at.desc()).limit(max(1, min(limit, 500)))).all()
    return [{"market_id": x.market_id, "outcome": x.outcome, "authority": x.authority,
        "source_url": x.source_url, "resolved_at": x.resolved_at, "verified_at": x.verified_at,
        "raw_payload_hash": x.raw_payload_hash, "verification_method": x.verification_method,
        "raw_status": x.raw_status} for x in rows]


@app.get("/api/v1/agent/verified-calibration", dependencies=[Depends(require_agent_admin)])
def agent_verified_calibration(db: Session = Depends(get_db)):
    rows = db.execute(select(Prediction, VerifiedPredictionOutcome).join(
        VerifiedPredictionOutcome, VerifiedPredictionOutcome.prediction_id == Prediction.id).join(
        VerifiedSettlement, (VerifiedSettlement.market_id == Prediction.market_id) &
        (VerifiedSettlement.outcome == VerifiedPredictionOutcome.outcome))
        .order_by(Prediction.created_at)).all()
    metrics = score_predictions([{"probability": p.ensemble, "outcome": v.outcome} for p, v in rows])
    return {"verified_n": len(rows), "metrics": metrics,
        "source": "VerifiedSettlement -> VerifiedPredictionOutcome",
        "warning": "Only outcomes verified against Polymarket Gamma market metadata are included. Metrics remain retrospective and do not prove future profitability."}


@app.get("/api/v1/agent/quant-validation", dependencies=[Depends(require_agent_admin)])
def agent_quant_validation(db: Session = Depends(get_db)):
    """Leakage-resistant diagnostics on one earliest pre-resolution forecast per verified market."""
    joined = db.execute(select(Prediction, VerifiedPredictionOutcome, VerifiedSettlement).join(
        VerifiedPredictionOutcome, VerifiedPredictionOutcome.prediction_id == Prediction.id).join(
        VerifiedSettlement, VerifiedSettlement.market_id == Prediction.market_id).where(
        VerifiedSettlement.outcome == VerifiedPredictionOutcome.outcome,
        Prediction.created_at <= VerifiedSettlement.resolved_at).order_by(Prediction.created_at)).all()
    records = [{"market_id": p.market_id, "created_at": p.created_at,
                "outcome": v.outcome, "ensemble": p.ensemble, "prior": p.prior}
               for p, v, settlement in joined]
    report = build_validation_report(records, min_total=settings.agent_quant_validation_min_n)
    report["source"] = "VerifiedSettlement + VerifiedPredictionOutcome + Prediction"
    report["warning"] = "One earliest pre-resolution forecast per market; chronological 70/30 holdout. This is retrospective research, not a live-trading signal."
    return report


@app.get("/api/v1/agent/decision-intelligence", dependencies=[Depends(require_agent_admin)])
def agent_decision_intelligence(limit: int = 100, db: Session = Depends(get_db)):
    """Stage 16F research ranking. Never emits an executable order instruction."""
    limit = max(1, min(int(limit), 250))
    joined = db.execute(select(Prediction, Market).join(Market, Market.id == Prediction.market_id)
                        .order_by(Prediction.created_at.desc()).limit(limit)).all()
    # Reuse the verified, market-deduplicated holdout report as the governance gate.
    verified = db.execute(select(Prediction, VerifiedPredictionOutcome, VerifiedSettlement).join(
        VerifiedPredictionOutcome, VerifiedPredictionOutcome.prediction_id == Prediction.id).join(
        VerifiedSettlement, VerifiedSettlement.market_id == Prediction.market_id).where(
        VerifiedSettlement.outcome == VerifiedPredictionOutcome.outcome,
        Prediction.created_at <= VerifiedSettlement.resolved_at).order_by(Prediction.created_at)).all()
    records = [{"market_id": p.market_id, "created_at": p.created_at, "outcome": v.outcome,
                "ensemble": p.ensemble, "prior": p.prior} for p, v, _ in verified]
    validation = build_validation_report(records, min_total=settings.agent_quant_validation_min_n)
    results = []
    for prediction, market in joined:
        evidence_rows = db.scalars(select(EventEvidence).where(EventEvidence.market_id == market.id)
                                   .order_by(EventEvidence.retrieved_at.desc()).limit(30)).all()
        evidence = [{"title": e.title, "summary": e.summary, "credibility_score": e.credibility_score,
                     "source_id": e.source_id, "published_at": e.published_at.isoformat() if e.published_at else None}
                    for e in evidence_rows]
        category = (prediction.input_snapshot or {}).get("category") if isinstance(prediction.input_snapshot, dict) else None
        candidate = decision_candidate(market.question, category, prediction.ensemble, prediction.prior,
                                       prediction.dispersion, evidence, validation)
        results.append({"market_id": market.id, "question": market.question, "prediction_id": prediction.id,
                        "created_at": prediction.created_at, **candidate})
    results.sort(key=lambda x: (x["research_candidate"], abs(x["raw_edge"]) * x["confidence_proxy"]), reverse=True)
    return {"stage": "16F", "generated_at": utcnow(), "candidate_count": sum(x["research_candidate"] for x in results),
            "scanned": len(results), "validation": {"status": validation.get("status"), "cohort_n": validation.get("cohort_n"),
            "test_n": validation.get("test_n"), "brier_skill_vs_market_prior": validation.get("brier_skill_vs_market_prior")},
            "decisions": results, "governance": {"paper_only": True, "live_execution_authorized": False,
            "specialist_models_trained": False, "note": "Event-specific templates are feature contracts, not fitted predictive models. Current probability remains the Stage 16E ensemble heuristic."}}


@app.post("/api/v1/agent/paper-trades/cycle", dependencies=[Depends(require_agent_admin)])
def agent_paper_trade_cycle(limit: int = 100, db: Session = Depends(get_db)):
    """Capture eligible prospective observations and settle them only from verified labels."""
    report = agent_decision_intelligence(limit=limit, db=db)
    captured = 0
    for item in report["decisions"]:
        if not item["research_candidate"] or db.scalar(select(PaperTrade).where(PaperTrade.prediction_id == item["prediction_id"])):
            continue
        side = "YES" if item["raw_edge"] > 0 else "NO"
        entry = item["market_probability"] if side == "YES" else 1.0 - item["market_probability"]
        probability = item["model_probability"] if side == "YES" else 1.0 - item["model_probability"]
        if not 0.01 <= entry <= 0.99:
            continue
        db.add(PaperTrade(prediction_id=item["prediction_id"], market_id=item["market_id"], side=side,
            entry_price=entry, stake_usd=1.0, model_probability=probability,
            market_probability=entry, edge=probability-entry, status="open"))
        captured += 1
    db.flush()
    open_rows = db.scalars(select(PaperTrade).where(PaperTrade.status == "open")).all()
    settled = 0
    for trade in open_rows:
        label = db.get(VerifiedSettlement, trade.market_id)
        if not label:
            continue
        won = (label.outcome == 1) if trade.side == "YES" else (label.outcome == 0)
        trade.outcome = label.outcome
        trade.realized_pnl_usd = (trade.stake_usd / trade.entry_price - trade.stake_usd) if won else -trade.stake_usd
        trade.status = "settled"
        trade.settled_at = label.verified_at
        settled += 1
    db.commit()
    rows = db.scalars(select(PaperTrade).order_by(PaperTrade.created_at.desc()).limit(500)).all()
    closed = [x for x in rows if x.status == "settled"]
    return {"captured": captured, "settled_this_cycle": settled, "open": sum(x.status == "open" for x in rows),
        "settled_total": len(closed), "realized_pnl_usd": round(sum(x.realized_pnl_usd or 0 for x in closed), 6),
        "stake_usd": 1.0, "execution": "virtual_only", "note": "Paper observations use market midpoint proxy and fixed $1 stake; settlement uses Gamma-verified outcomes only. Fees, spread, queue position and slippage are not simulated."}

@app.get("/api/v1/agent/paper-trades", dependencies=[Depends(require_agent_admin)])
def agent_paper_trades(limit: int = 100, db: Session = Depends(get_db)):
    rows = db.scalars(select(PaperTrade).order_by(PaperTrade.created_at.desc()).limit(max(1, min(limit, 500)))).all()
    return {"count": len(rows), "trades": [{"prediction_id": x.prediction_id, "market_id": x.market_id,
        "side": x.side, "entry_price": x.entry_price, "stake_usd": x.stake_usd, "edge": x.edge,
        "status": x.status, "outcome": x.outcome, "realized_pnl_usd": x.realized_pnl_usd,
        "created_at": x.created_at, "settled_at": x.settled_at} for x in rows],
        "execution": "virtual_only"}

@app.post("/api/v1/agent/entity-resolution", dependencies=[Depends(require_agent_admin)])
def agent_entity_resolution(payload: dict):
    query = str(payload.get("query") or "").strip()
    candidates = payload.get("candidates") or []
    if not query or not isinstance(candidates, list):
        raise HTTPException(422, "query and candidates[] are required")
    return resolve_entity(query, candidates)


@app.post("/api/v1/agent/intelligence/refresh", dependencies=[Depends(require_agent_admin)])
async def refresh_agent_intelligence(db: Session = Depends(get_db)):
    settlements = await scan_and_verify_settlements(db, settings.agent_settlement_scan_limit)
    evidence = await collect_external_evidence(db)
    return {"settlements": settlements, "evidence": evidence,
        "status": "completed", "note": "Only strict Gamma-confirmed settlements become verified training labels."}


@app.get("/api/v1/agent/worker-status")
def agent_worker_status(db: Session = Depends(get_db)):
    row = db.get(AgentWorkerState, "primary")
    if row is None:
        return {"status": "not_started", "heartbeat_at": None, "last_cycle_at": None,
                "cycle_count": 0, "markets_scanned": 0, "signals_evaluated": 0,
                "orders_submitted": 0, "last_error": None}
    return {"status": row.status, "worker_id": row.worker_id, "heartbeat_at": row.heartbeat_at,
            "last_cycle_at": row.last_cycle_at, "cycle_count": row.cycle_count,
            "markets_scanned": row.markets_scanned, "signals_evaluated": row.signals_evaluated,
            "orders_submitted": row.orders_submitted, "last_error": row.last_error}

@app.get("/api/v1/agent/orders", dependencies=[Depends(require_agent_admin)])
def agent_orders(limit: int = 100, db: Session = Depends(get_db)):
    rows = db.scalars(select(AgentOrder).order_by(AgentOrder.created_at.desc()).limit(max(1, min(limit, 500)))).all()
    return [{"client_order_id": x.client_order_id, "exchange_order_id": x.exchange_order_id,
             "market_id": x.market_id, "token_id": x.token_id, "category": x.category,
             "side": x.side, "limit_price": x.limit_price, "size": x.size,
             "notional_usd": x.notional_usd, "mode": x.mode, "status": x.status,
             "response": x.response, "created_at": x.created_at} for x in rows]


@app.get("/api/v1/agent/signals", dependencies=[Depends(require_agent_admin)])
def agent_signals(limit: int = 100, db: Session = Depends(get_db)):
    rows = db.scalars(select(AgentSignal).order_by(AgentSignal.last_evaluated_at.desc()).limit(max(1, min(limit, 500)))).all()
    return [{"prediction_id": x.prediction_id, "market_id": x.market_id, "token_id": x.token_id,
             "category": x.category, "status": x.status, "model_probability": x.model_probability,
             "market_ask": x.market_ask, "net_edge": x.net_edge, "proposed_size_usd": x.proposed_size_usd,
             "reasons": x.reasons, "exchange_order_id": x.exchange_order_id,
             "last_evaluated_at": x.last_evaluated_at} for x in rows]


# Stage 19: identity assurance, recoverable access, revocable sessions and auditability.
from email.message import EmailMessage
import smtplib

def _send_auth_email(to_email: str, subject: str, body: str):
    if not (settings.auth_smtp_host and settings.auth_email_from):
        if settings.app_env.lower() == "production":
            raise HTTPException(503, "Email delivery is not configured")
        return False
    msg = EmailMessage(); msg["Subject"] = subject; msg["From"] = settings.auth_email_from; msg["To"] = to_email; msg.set_content(body)
    with smtplib.SMTP(settings.auth_smtp_host, settings.auth_smtp_port, timeout=10) as smtp:
        if settings.auth_smtp_starttls: smtp.starttls()
        if settings.auth_smtp_username: smtp.login(settings.auth_smtp_username, settings.auth_smtp_password)
        smtp.send_message(msg)
    return True

def _create_auth_challenge(db: Session, identity: CustomerIdentity, purpose: str, minutes: int):
    recent = db.scalar(select(func.count()).select_from(CustomerAuthChallenge).where(
        CustomerAuthChallenge.customer_id == identity.customer_id,
        CustomerAuthChallenge.purpose == purpose,
        CustomerAuthChallenge.created_at >= utcnow() - timedelta(hours=1))) or 0
    if recent >= 5:
        raise HTTPException(429, "Too many requests. Try again later.")
    raw = secrets.token_urlsafe(32)
    db.add(CustomerAuthChallenge(id=secrets.token_urlsafe(16), customer_id=identity.customer_id, purpose=purpose, token_hash=sha256(raw.encode()).hexdigest(), expires_at=utcnow()+timedelta(minutes=minutes)))
    db.commit()
    return raw

def _consume_auth_challenge(db: Session, token: str, purpose: str):
    digest = sha256(token.encode()).hexdigest()
    row = db.scalars(select(CustomerAuthChallenge).where(CustomerAuthChallenge.token_hash==digest, CustomerAuthChallenge.purpose==purpose)).first()
    if row is None or row.used_at is not None or row.expires_at.replace(tzinfo=timezone.utc) < utcnow():
        raise HTTPException(400, "This link is invalid or expired. Request a new one.")
    row.used_at = utcnow(); db.commit()
    return db.get(CustomerIdentity, row.customer_id)

class AuthTokenIn(BaseModel):
    token: str = Field(min_length=20, max_length=300)

class PasswordResetRequestIn(BaseModel):
    email: str = Field(min_length=5, max_length=254)

class PasswordResetIn(BaseModel):
    token: str = Field(min_length=20, max_length=300)
    new_password: str = Field(min_length=12, max_length=128)



# Stage 20: enterprise organizations, tenant-scoped workspaces and RBAC.
ORG_ROLES = {"owner": 4, "admin": 3, "analyst": 2, "read_only": 1}

def _org_member(db: Session, organization_id: str, identity: CustomerIdentity):
    member = db.scalars(select(OrganizationMembership).where(OrganizationMembership.organization_id == organization_id, OrganizationMembership.customer_id == identity.customer_id)).first()
    if member is None: raise HTTPException(404, "Organization not found")
    return member

def _require_org_role(db: Session, organization_id: str, identity: CustomerIdentity, minimum: str):
    member = _org_member(db, organization_id, identity)
    if ORG_ROLES.get(member.role, 0) < ORG_ROLES[minimum]: raise HTTPException(403, "Your organization role does not permit this action")
    return member

def _org_audit(db: Session, organization_id: str, actor: str, event: str, target: str | None = None, details: dict | None = None):
    db.add(OrganizationAuditEvent(organization_id=organization_id, actor_customer_id=actor, event_type=event, target_customer_id=target, details=details or {}))

class OrganizationCreateIn(BaseModel):
    name: str = Field(min_length=2, max_length=140)
    slug: str = Field(min_length=2, max_length=80, pattern=r"^[a-z0-9]+(?:-[a-z0-9]+)*$")

class OrganizationInviteIn(BaseModel):
    email: str = Field(min_length=5, max_length=254)
    role: Literal["admin", "analyst", "read_only"] = "analyst"

class OrganizationRoleIn(BaseModel):
    role: Literal["admin", "analyst", "read_only"]

class OrganizationWorkspaceIn(BaseModel):
    name: str = Field(min_length=2, max_length=140)
    description: str = Field(default="", max_length=1000)
    content: dict = Field(default_factory=dict)

@app.post("/api/v1/customer/organizations", status_code=201)
def create_organization(payload: OrganizationCreateIn, identity=Depends(_customer_session), db: Session=Depends(get_db)):
    if db.scalars(select(Organization).where(Organization.slug == payload.slug)).first(): raise HTTPException(409, "Organization slug is already in use")
    org = Organization(id="org_" + secrets.token_urlsafe(18), name=payload.name.strip(), slug=payload.slug, created_by_customer_id=identity.customer_id)
    db.add(org); db.flush()
    db.add(OrganizationMembership(id=secrets.token_urlsafe(18), organization_id=org.id, customer_id=identity.customer_id, role="owner"))
    _org_audit(db, org.id, identity.customer_id, "organization_created", details={"name": org.name})
    try: db.commit()
    except IntegrityError: db.rollback(); raise HTTPException(409, "Organization slug is already in use")
    return {"id":org.id,"name":org.name,"slug":org.slug,"role":"owner","created_at":org.created_at}

@app.get("/api/v1/customer/organizations")
def list_organizations(identity=Depends(_customer_session), db: Session=Depends(get_db)):
    rows = db.execute(select(Organization, OrganizationMembership.role).join(OrganizationMembership, OrganizationMembership.organization_id == Organization.id).where(OrganizationMembership.customer_id == identity.customer_id).order_by(Organization.created_at.desc())).all()
    return {"organizations":[{"id":o.id,"name":o.name,"slug":o.slug,"role":role,"created_at":o.created_at} for o, role in rows]}

@app.get("/api/v1/customer/organizations/{organization_id}")
def get_organization(organization_id: str, identity=Depends(_customer_session), db: Session=Depends(get_db)):
    member = _org_member(db, organization_id, identity); org = db.get(Organization, organization_id)
    count = db.scalar(select(func.count()).select_from(OrganizationMembership).where(OrganizationMembership.organization_id == organization_id)) or 0
    return {"id":org.id,"name":org.name,"slug":org.slug,"role":member.role,"member_count":count,"created_at":org.created_at}

@app.post("/api/v1/customer/organizations/{organization_id}/invitations")
def invite_organization_member(organization_id: str, payload: OrganizationInviteIn, identity=Depends(_customer_session), db: Session=Depends(get_db)):
    _require_org_role(db, organization_id, identity, "admin")
    email = payload.email.strip().lower()
    if not re.fullmatch(r"[^@\s]+@[^@\s]+\.[^@\s]+", email): raise HTTPException(422, "Enter a valid email address")
    target = db.scalars(select(CustomerIdentity).where(CustomerIdentity.email == email, CustomerIdentity.disabled.is_(False))).first()
    if target and db.scalars(select(OrganizationMembership).where(OrganizationMembership.organization_id == organization_id, OrganizationMembership.customer_id == target.customer_id)).first(): raise HTTPException(409, "This customer is already a member")
    pending = db.scalars(select(OrganizationInvitation).where(OrganizationInvitation.organization_id == organization_id, OrganizationInvitation.email == email, OrganizationInvitation.accepted_at.is_(None), OrganizationInvitation.revoked_at.is_(None), OrganizationInvitation.expires_at > utcnow())).first()
    if pending: raise HTTPException(409, "An active invitation already exists for this email")
    raw = secrets.token_urlsafe(36); row = OrganizationInvitation(id=secrets.token_urlsafe(18), organization_id=organization_id, email=email, role=payload.role, token_hash=sha256(raw.encode()).hexdigest(), invited_by_customer_id=identity.customer_id, expires_at=utcnow()+timedelta(days=7))
    db.add(row); _org_audit(db, organization_id, identity.customer_id, "member_invited", details={"email":email,"role":payload.role}); db.commit()
    org = db.get(Organization, organization_id); base = settings.auth_public_base_url.rstrip("/")
    link = f"{base}/accept-invitation?token={raw}" if base else raw
    sent = _send_auth_email(email, f"Invitation to join {org.name} on PolyEdge", f"You have been invited as {payload.role}. Accept within 7 days: {link}")
    return {"invitation_id":row.id,"email":email,"role":payload.role,"expires_at":row.expires_at,"delivery":"email_sent" if sent else "token_returned_for_development", **({"token":raw} if not sent and settings.app_env.lower() != "production" else {})}

@app.post("/api/v1/customer/organizations/invitations/accept")
def accept_organization_invitation(payload: AuthTokenIn, identity=Depends(_customer_session), db: Session=Depends(get_db)):
    digest = sha256(payload.token.encode()).hexdigest()
    invitation = db.scalars(select(OrganizationInvitation).where(OrganizationInvitation.token_hash == digest)).first()
    if invitation is None or invitation.accepted_at is not None or invitation.revoked_at is not None or invitation.expires_at.replace(tzinfo=timezone.utc) < utcnow(): raise HTTPException(400, "Invitation is invalid, expired or already used")
    if invitation.email.lower() != identity.email.lower(): raise HTTPException(403, "Sign in with the email address that received this invitation")
    if not identity.email_verified: raise HTTPException(403, "Verify your email before joining an organization")
    existing = db.scalars(select(OrganizationMembership).where(OrganizationMembership.organization_id == invitation.organization_id, OrganizationMembership.customer_id == identity.customer_id)).first()
    if existing: raise HTTPException(409, "You are already a member of this organization")
    invitation.accepted_at = utcnow(); db.add(OrganizationMembership(id=secrets.token_urlsafe(18), organization_id=invitation.organization_id, customer_id=identity.customer_id, role=invitation.role))
    _org_audit(db, invitation.organization_id, identity.customer_id, "invitation_accepted", details={"role":invitation.role}); db.commit()
    return {"accepted":True,"organization_id":invitation.organization_id,"role":invitation.role}

@app.get("/api/v1/customer/organizations/{organization_id}/invitations")
def list_organization_invitations(organization_id: str, identity=Depends(_customer_session), db: Session=Depends(get_db)):
    _require_org_role(db, organization_id, identity, "admin")
    rows = db.scalars(select(OrganizationInvitation).where(OrganizationInvitation.organization_id == organization_id, OrganizationInvitation.accepted_at.is_(None), OrganizationInvitation.revoked_at.is_(None), OrganizationInvitation.expires_at > utcnow()).order_by(OrganizationInvitation.created_at.desc())).all()
    return {"invitations":[{"id":x.id,"email":x.email,"role":x.role,"expires_at":x.expires_at,"created_at":x.created_at} for x in rows]}

@app.delete("/api/v1/customer/organizations/{organization_id}/invitations/{invitation_id}")
def revoke_organization_invitation(organization_id: str, invitation_id: str, identity=Depends(_customer_session), db: Session=Depends(get_db)):
    _require_org_role(db, organization_id, identity, "admin")
    row = db.scalars(select(OrganizationInvitation).where(OrganizationInvitation.id == invitation_id, OrganizationInvitation.organization_id == organization_id)).first()
    if row is None: raise HTTPException(404, "Invitation not found")
    if row.accepted_at is not None: raise HTTPException(409, "Invitation has already been accepted")
    row.revoked_at = utcnow(); _org_audit(db, organization_id, identity.customer_id, "invitation_revoked", details={"invitation_id":invitation_id}); db.commit()
    return {"revoked":True,"invitation_id":invitation_id}

@app.get("/api/v1/customer/organizations/{organization_id}/members")
def list_organization_members(organization_id: str, identity=Depends(_customer_session), db: Session=Depends(get_db)):
    _org_member(db, organization_id, identity)
    rows = db.execute(select(CustomerIdentity, OrganizationMembership).join(OrganizationMembership, OrganizationMembership.customer_id == CustomerIdentity.customer_id).where(OrganizationMembership.organization_id == organization_id).order_by(OrganizationMembership.joined_at)).all()
    return {"members":[{"customer_id":i.customer_id,"email":i.email,"display_name":i.display_name,"role":m.role,"joined_at":m.joined_at} for i,m in rows]}

@app.patch("/api/v1/customer/organizations/{organization_id}/members/{customer_id}")
def update_organization_member(organization_id: str, customer_id: str, payload: OrganizationRoleIn, identity=Depends(_customer_session), db: Session=Depends(get_db)):
    actor = _require_org_role(db, organization_id, identity, "admin")
    target = db.scalars(select(OrganizationMembership).where(OrganizationMembership.organization_id == organization_id, OrganizationMembership.customer_id == customer_id)).first()
    if target is None: raise HTTPException(404, "Member not found")
    if target.role == "owner": raise HTTPException(409, "The owner role cannot be changed here")
    if actor.role != "owner" and target.role == "admin": raise HTTPException(403, "Only the owner can change an administrator role")
    target.role = payload.role; _org_audit(db, organization_id, identity.customer_id, "member_role_changed", customer_id, {"role":payload.role}); db.commit()
    return {"customer_id":customer_id,"role":target.role}

@app.delete("/api/v1/customer/organizations/{organization_id}/members/{customer_id}")
def remove_organization_member(organization_id: str, customer_id: str, identity=Depends(_customer_session), db: Session=Depends(get_db)):
    actor = _require_org_role(db, organization_id, identity, "admin")
    target = db.scalars(select(OrganizationMembership).where(OrganizationMembership.organization_id == organization_id, OrganizationMembership.customer_id == customer_id)).first()
    if target is None: raise HTTPException(404, "Member not found")
    if target.role == "owner": raise HTTPException(409, "The organization owner cannot be removed")
    if actor.role != "owner" and target.role == "admin": raise HTTPException(403, "Only the owner can remove an administrator")
    db.delete(target); _org_audit(db, organization_id, identity.customer_id, "member_removed", customer_id); db.commit()
    return {"removed":True,"customer_id":customer_id}

@app.post("/api/v1/customer/organizations/{organization_id}/workspaces", status_code=201)
def create_org_workspace(organization_id: str, payload: OrganizationWorkspaceIn, identity=Depends(_customer_session), db: Session=Depends(get_db)):
    _require_org_role(db, organization_id, identity, "analyst")
    if len(json.dumps(payload.content, ensure_ascii=False)) > 100_000: raise HTTPException(413, "Workspace content exceeds 100 KB")
    row = OrganizationWorkspace(id=secrets.token_urlsafe(18), organization_id=organization_id, name=payload.name.strip(), description=payload.description.strip(), content=payload.content, created_by_customer_id=identity.customer_id, updated_by_customer_id=identity.customer_id)
    db.add(row); _org_audit(db, organization_id, identity.customer_id, "workspace_created", details={"workspace_id":row.id,"name":row.name}); db.commit()
    return {"id":row.id,"name":row.name,"description":row.description,"content":row.content,"created_at":row.created_at,"updated_at":row.updated_at}

@app.get("/api/v1/customer/organizations/{organization_id}/workspaces")
def list_org_workspaces(organization_id: str, identity=Depends(_customer_session), db: Session=Depends(get_db)):
    _org_member(db, organization_id, identity)
    rows = db.scalars(select(OrganizationWorkspace).where(OrganizationWorkspace.organization_id == organization_id).order_by(OrganizationWorkspace.updated_at.desc()).limit(100)).all()
    return {"workspaces":[{"id":x.id,"name":x.name,"description":x.description,"content":x.content,"updated_at":x.updated_at} for x in rows]}

@app.patch("/api/v1/customer/organizations/{organization_id}/workspaces/{workspace_id}")
def update_org_workspace(organization_id: str, workspace_id: str, payload: OrganizationWorkspaceIn, identity=Depends(_customer_session), db: Session=Depends(get_db)):
    _require_org_role(db, organization_id, identity, "analyst")
    row = db.scalars(select(OrganizationWorkspace).where(OrganizationWorkspace.id == workspace_id, OrganizationWorkspace.organization_id == organization_id)).first()
    if row is None: raise HTTPException(404, "Workspace not found")
    if len(json.dumps(payload.content, ensure_ascii=False)) > 100_000: raise HTTPException(413, "Workspace content exceeds 100 KB")
    row.name=payload.name.strip(); row.description=payload.description.strip(); row.content=payload.content; row.updated_by_customer_id=identity.customer_id
    _org_audit(db, organization_id, identity.customer_id, "workspace_updated", details={"workspace_id":row.id}); db.commit()
    return {"id":row.id,"name":row.name,"updated_at":row.updated_at}

@app.get("/api/v1/customer/organizations/{organization_id}/usage")
def organization_usage(organization_id: str, identity=Depends(_customer_session), db: Session=Depends(get_db)):
    _require_org_role(db, organization_id, identity, "admin")
    member_ids = select(OrganizationMembership.customer_id).where(OrganizationMembership.organization_id == organization_id)
    used = db.scalar(select(func.coalesce(func.sum(UsageEvent.quantity),0)).where(UsageEvent.customer_id.in_(member_ids), UsageEvent.period == _month_key())) or 0
    subs = db.scalars(select(CustomerSubscription).where(CustomerSubscription.customer_id.in_(member_ids)).order_by(CustomerSubscription.created_at.desc())).all()
    return {"period":_month_key(),"organization_id":organization_id,"member_count":db.scalar(select(func.count()).select_from(OrganizationMembership).where(OrganizationMembership.organization_id == organization_id)) or 0,"requests_used":int(used),"member_subscriptions":[{"customer_id":x.customer_id,"plan_id":x.plan_id,"status":x.status,"period_end":x.current_period_end} for x in subs]}

@app.get("/api/v1/customer/organizations/{organization_id}/audit")
def organization_audit(organization_id: str, identity=Depends(_customer_session), db: Session=Depends(get_db)):
    _require_org_role(db, organization_id, identity, "admin")
    rows = db.scalars(select(OrganizationAuditEvent).where(OrganizationAuditEvent.organization_id == organization_id).order_by(OrganizationAuditEvent.created_at.desc()).limit(200)).all()
    return {"events":[{"actor_customer_id":x.actor_customer_id,"event_type":x.event_type,"target_customer_id":x.target_customer_id,"details":x.details,"created_at":x.created_at} for x in rows]}


@app.post("/api/v1/customer/auth/verification/request")
def request_email_verification(identity=Depends(_customer_session), db: Session=Depends(get_db)):
    if identity.email_verified: return {"status":"already_verified"}
    token = _create_auth_challenge(db, identity, "verify_email", 30)
    url = f"{settings.auth_public_base_url.rstrip('/')}/verify-email?token={token}" if settings.auth_public_base_url else token
    sent = _send_auth_email(identity.email, "Verify your PolyEdge email", f"Use this one-time link within 30 minutes: {url}")
    db.add(CustomerAuditEvent(customer_id=identity.customer_id,event_type="verification_requested",details={})) ; db.commit()
    return {"status":"sent" if sent else "development_token", **({"token":token} if not sent else {})}

@app.post("/api/v1/customer/auth/verification/confirm")
def confirm_email_verification(payload: AuthTokenIn, db: Session=Depends(get_db)):
    identity = _consume_auth_challenge(db, payload.token, "verify_email")
    identity.email_verified = True
    db.add(CustomerAuditEvent(customer_id=identity.customer_id,event_type="email_verified",details={})) ; db.commit()
    return {"verified":True}

@app.post("/api/v1/customer/auth/password-reset/request")
def request_password_reset(payload: PasswordResetRequestIn, db: Session=Depends(get_db)):
    email = payload.email.strip().lower()
    identity = db.scalars(select(CustomerIdentity).where(CustomerIdentity.email==email, CustomerIdentity.disabled.is_(False))).first()
    # Identical response avoids account enumeration. Never return reset tokens in production.
    if identity:
        try:
            token = _create_auth_challenge(db, identity, "password_reset", 20)
        except HTTPException:
            return {"message":"If the account exists, reset instructions have been sent."}
        url = f"{settings.auth_public_base_url.rstrip('/')}/reset-password?token={token}" if settings.auth_public_base_url else token
        try:
            sent = _send_auth_email(identity.email, "Reset your PolyEdge password", f"Use this one-time link within 20 minutes: {url}")
        except HTTPException:
            sent = False
        if not sent and settings.app_env.lower() != "production": return {"message":"If the account exists, reset instructions have been created.","development_token":token}
    return {"message":"If the account exists, reset instructions have been sent."}

@app.post("/api/v1/customer/auth/password-reset/confirm")
def confirm_password_reset(payload: PasswordResetIn, db: Session=Depends(get_db)):
    identity = _consume_auth_challenge(db, payload.token, "password_reset")
    identity.password_hash = _password_hash(payload.new_password)
    for session in db.scalars(select(CustomerSession).where(CustomerSession.customer_id==identity.customer_id, CustomerSession.revoked_at.is_(None))).all(): session.revoked_at = utcnow()
    db.add(CustomerAuditEvent(customer_id=identity.customer_id,event_type="password_reset",details={"all_sessions_revoked":True})) ; db.commit()
    return {"password_reset":True,"sessions_revoked":True}

@app.post("/api/v1/customer/auth/logout")
def customer_logout(authorization: str | None=Header(default=None), db: Session=Depends(get_db)):
    identity = _session_identity(authorization, db)
    claims = json.loads(_b64d(authorization[7:].split(".",1)[0]))
    session = db.get(CustomerSession, claims["sid"]); session.revoked_at = utcnow()
    db.add(CustomerAuditEvent(customer_id=identity.customer_id,event_type="logout",details={})) ; db.commit()
    return {"logged_out":True}

@app.get("/api/v1/customer/sessions")
def list_customer_sessions(identity=Depends(_customer_session), db: Session=Depends(get_db)):
    rows = db.scalars(select(CustomerSession).where(CustomerSession.customer_id==identity.customer_id).order_by(CustomerSession.created_at.desc()).limit(50)).all()
    return {"sessions":[{"id":x.id,"created_at":x.created_at,"last_seen_at":x.last_seen_at,"expires_at":x.expires_at,"revoked":x.revoked_at is not None,"user_agent":x.user_agent} for x in rows]}

@app.delete("/api/v1/customer/sessions/{session_id}")
def revoke_customer_session(session_id: str, identity=Depends(_customer_session), db: Session=Depends(get_db)):
    row=db.get(CustomerSession,session_id)
    if row is None or row.customer_id != identity.customer_id: raise HTTPException(404,"Session not found")
    row.revoked_at=utcnow(); db.add(CustomerAuditEvent(customer_id=identity.customer_id,event_type="session_revoked",details={"session_id":session_id})); db.commit()
    return {"revoked":True}

@app.get("/api/v1/customer/security/audit")
def customer_security_audit(identity=Depends(_customer_session), db: Session=Depends(get_db)):
    rows=db.scalars(select(CustomerAuditEvent).where(CustomerAuditEvent.customer_id==identity.customer_id).order_by(CustomerAuditEvent.created_at.desc()).limit(100)).all()
    return {"events":[{"event_type":x.event_type,"details":x.details,"created_at":x.created_at} for x in rows]}

# ---------------------------------------------------------------------------
# Stage 21 — institutional research collaboration and forecast governance.
# ---------------------------------------------------------------------------
class TeamForecastIn(BaseModel):
    title: str = Field(min_length=3, max_length=180)
    market_id: str = Field(min_length=2, max_length=180)
    category: str = Field(default="general", min_length=2, max_length=80)
    thesis: str = Field(min_length=20, max_length=8000)
    probability: float = Field(ge=0, le=1)
    confidence: float = Field(ge=0, le=1)
    horizon: str = Field(default="unspecified", max_length=80)
    workspace_id: str | None = Field(default=None, max_length=80)
    evidence: list[dict] = Field(default_factory=list, max_length=30)

class TeamForecastReviewIn(BaseModel):
    verdict: Literal["support", "challenge", "abstain"]
    rationale: str = Field(min_length=20, max_length=4000)

class TeamForecastDecisionIn(BaseModel):
    decision: Literal["approved", "rejected"]
    rationale: str = Field(default="", max_length=4000)

class TeamForecastResolveIn(BaseModel):
    outcome: float = Field(ge=0, le=1)
    rationale: str = Field(min_length=10, max_length=2000)


def _team_forecast_payload(row: TeamForecast, db: Session):
    reviews = db.scalars(select(TeamForecastReview).where(TeamForecastReview.forecast_id == row.id).order_by(TeamForecastReview.created_at)).all()
    return {"id":row.id,"organization_id":row.organization_id,"workspace_id":row.workspace_id,
        "author_customer_id":row.author_customer_id,"title":row.title,"market_id":row.market_id,
        "category":row.category,"thesis":row.thesis,"probability":row.probability,
        "confidence":row.confidence,"horizon":row.horizon,"evidence":row.evidence,
        "status":row.status,"resolved_outcome":row.resolved_outcome,"brier_score":row.brier_score,
        "created_at":row.created_at,"updated_at":row.updated_at,
        "reviews":[{"reviewer_customer_id":r.reviewer_customer_id,"verdict":r.verdict,"rationale":r.rationale,"created_at":r.created_at} for r in reviews]}

@app.post("/api/v1/customer/organizations/{organization_id}/research/forecasts", status_code=201)
def create_team_forecast(organization_id: str, payload: TeamForecastIn, identity=Depends(_customer_session), db: Session=Depends(get_db)):
    _require_org_role(db, organization_id, identity, "analyst")
    if len(json.dumps(payload.evidence, ensure_ascii=False)) > 20000: raise HTTPException(413, "Evidence metadata exceeds 20 KB")
    if payload.workspace_id and db.scalars(select(OrganizationWorkspace).where(OrganizationWorkspace.id == payload.workspace_id, OrganizationWorkspace.organization_id == organization_id)).first() is None:
        raise HTTPException(404, "Workspace not found in this organization")
    row = TeamForecast(id="tf_"+secrets.token_urlsafe(18), organization_id=organization_id,
        workspace_id=payload.workspace_id, author_customer_id=identity.customer_id,
        title=payload.title.strip(), market_id=payload.market_id.strip(), category=payload.category.strip().lower(),
        thesis=payload.thesis.strip(), probability=payload.probability, confidence=payload.confidence,
        horizon=payload.horizon.strip(), evidence=payload.evidence, status="in_review")
    db.add(row); _org_audit(db, organization_id, identity.customer_id, "team_forecast_submitted", details={"forecast_id":row.id,"market_id":row.market_id})
    db.commit(); db.refresh(row)
    return _team_forecast_payload(row, db)

@app.get("/api/v1/customer/organizations/{organization_id}/research/forecasts")
def list_team_forecasts(organization_id: str, status: str | None = None, identity=Depends(_customer_session), db: Session=Depends(get_db)):
    _org_member(db, organization_id, identity)
    query = select(TeamForecast).where(TeamForecast.organization_id == organization_id)
    if status:
        if status not in {"in_review","approved","rejected","resolved"}: raise HTTPException(422, "Invalid forecast status")
        query = query.where(TeamForecast.status == status)
    rows = db.scalars(query.order_by(TeamForecast.created_at.desc()).limit(250)).all()
    return {"forecasts":[_team_forecast_payload(x, db) for x in rows]}

@app.get("/api/v1/customer/organizations/{organization_id}/research/forecasts/{forecast_id}")
def get_team_forecast(organization_id: str, forecast_id: str, identity=Depends(_customer_session), db: Session=Depends(get_db)):
    _org_member(db, organization_id, identity)
    row = db.scalars(select(TeamForecast).where(TeamForecast.id == forecast_id, TeamForecast.organization_id == organization_id)).first()
    if row is None: raise HTTPException(404, "Forecast not found")
    return _team_forecast_payload(row, db)

@app.post("/api/v1/customer/organizations/{organization_id}/research/forecasts/{forecast_id}/reviews", status_code=201)
def review_team_forecast(organization_id: str, forecast_id: str, payload: TeamForecastReviewIn, identity=Depends(_customer_session), db: Session=Depends(get_db)):
    _require_org_role(db, organization_id, identity, "analyst")
    row = db.scalars(select(TeamForecast).where(TeamForecast.id == forecast_id, TeamForecast.organization_id == organization_id)).first()
    if row is None: raise HTTPException(404, "Forecast not found")
    if row.author_customer_id == identity.customer_id: raise HTTPException(403, "Authors cannot review their own forecasts")
    if row.status not in {"in_review","approved"}: raise HTTPException(409, "This forecast is not open for review")
    existing = db.scalars(select(TeamForecastReview).where(TeamForecastReview.forecast_id == forecast_id, TeamForecastReview.reviewer_customer_id == identity.customer_id)).first()
    if existing: raise HTTPException(409, "You have already reviewed this forecast")
    review = TeamForecastReview(id="tfr_"+secrets.token_urlsafe(16), organization_id=organization_id, forecast_id=forecast_id,
        reviewer_customer_id=identity.customer_id, verdict=payload.verdict, rationale=payload.rationale.strip())
    db.add(review); _org_audit(db, organization_id, identity.customer_id, "team_forecast_reviewed", row.author_customer_id, {"forecast_id":forecast_id,"verdict":payload.verdict})
    db.commit(); return {"id":review.id,"forecast_id":forecast_id,"verdict":review.verdict,"created_at":review.created_at}

@app.post("/api/v1/customer/organizations/{organization_id}/research/forecasts/{forecast_id}/decision")
def decide_team_forecast(organization_id: str, forecast_id: str, payload: TeamForecastDecisionIn, identity=Depends(_customer_session), db: Session=Depends(get_db)):
    _require_org_role(db, organization_id, identity, "admin")
    row = db.scalars(select(TeamForecast).where(TeamForecast.id == forecast_id, TeamForecast.organization_id == organization_id)).first()
    if row is None: raise HTTPException(404, "Forecast not found")
    if row.status != "in_review": raise HTTPException(409, "Only forecasts under review can receive a decision")
    reviews = db.scalars(select(TeamForecastReview).where(TeamForecastReview.forecast_id == forecast_id)).all()
    if not any(r.reviewer_customer_id != row.author_customer_id for r in reviews): raise HTTPException(409, "At least one independent peer review is required")
    if identity.customer_id == row.author_customer_id: raise HTTPException(403, "Authors cannot approve their own forecasts")
    row.status = payload.decision
    decision = TeamForecastDecision(id="tfd_"+secrets.token_urlsafe(16), organization_id=organization_id,
        forecast_id=forecast_id, decided_by_customer_id=identity.customer_id, decision=payload.decision, rationale=payload.rationale.strip())
    db.add(decision); _org_audit(db, organization_id, identity.customer_id, "team_forecast_decision", row.author_customer_id, {"forecast_id":forecast_id,"decision":payload.decision})
    db.commit(); return {"forecast_id":forecast_id,"status":row.status,"decision_id":decision.id}

@app.post("/api/v1/customer/organizations/{organization_id}/research/forecasts/{forecast_id}/resolve")
def resolve_team_forecast(organization_id: str, forecast_id: str, payload: TeamForecastResolveIn, identity=Depends(_customer_session), db: Session=Depends(get_db)):
    _require_org_role(db, organization_id, identity, "admin")
    row = db.scalars(select(TeamForecast).where(TeamForecast.id == forecast_id, TeamForecast.organization_id == organization_id)).first()
    if row is None: raise HTTPException(404, "Forecast not found")
    if row.status != "approved": raise HTTPException(409, "Only approved forecasts can be resolved")
    row.resolved_outcome = payload.outcome; row.brier_score = (row.probability - payload.outcome) ** 2
    row.status = "resolved"; row.resolved_by_customer_id = identity.customer_id; row.resolved_at = utcnow()
    _org_audit(db, organization_id, identity.customer_id, "team_forecast_resolved", row.author_customer_id,
        {"forecast_id":forecast_id,"outcome":payload.outcome,"brier_score":row.brier_score,"rationale":payload.rationale.strip()})
    db.commit(); return {"forecast_id":forecast_id,"status":"resolved","brier_score":row.brier_score}

@app.get("/api/v1/customer/organizations/{organization_id}/research/performance")
def team_research_performance(organization_id: str, identity=Depends(_customer_session), db: Session=Depends(get_db)):
    _org_member(db, organization_id, identity)
    rows = db.scalars(select(TeamForecast).where(TeamForecast.organization_id == organization_id, TeamForecast.status == "resolved")).all()
    grouped = {}
    for row in rows:
        item = grouped.setdefault(row.author_customer_id, {"customer_id":row.author_customer_id,"resolved_forecasts":0,"mean_brier_score":0.0,"mean_confidence":0.0})
        item["resolved_forecasts"] += 1; item["mean_brier_score"] += float(row.brier_score or 0); item["mean_confidence"] += row.confidence
    for item in grouped.values():
        n=item["resolved_forecasts"]; item["mean_brier_score"]=round(item["mean_brier_score"]/n,6); item["mean_confidence"]=round(item["mean_confidence"]/n,4)
    overall = round(sum(float(x.brier_score or 0) for x in rows)/len(rows),6) if rows else None
    return {"organization_id":organization_id,"resolved_count":len(rows),"team_mean_brier_score":overall,"contributors":sorted(grouped.values(),key=lambda x:x["mean_brier_score"])}

@app.get("/api/v1/customer/organizations/{organization_id}/research/analytics")
def team_research_analytics(organization_id: str, identity=Depends(_customer_session), db: Session=Depends(get_db)):
    """Organization-scoped scoring and calibration report from resolved team forecasts."""
    _org_member(db, organization_id, identity)
    rows = db.scalars(select(TeamForecast).where(
        TeamForecast.organization_id == organization_id,
        TeamForecast.status == "resolved",
        TeamForecast.resolved_outcome.is_not(None)
    ).order_by(TeamForecast.resolved_at.asc())).all()
    report = forecast_performance([{"probability":r.probability,"outcome":r.resolved_outcome,
        "category":r.category,"confidence":r.confidence,"forecast_id":r.id,
        "created_at":r.created_at.isoformat() if r.created_at else None,
        "resolved_at":r.resolved_at.isoformat() if r.resolved_at else None} for r in rows])
    _org_audit(db, organization_id, identity.customer_id, "research_performance_report_viewed",
        details={"sample_size":report["sample_size"],"report_version":"25E.1"})
    db.commit()
    return {"organization_id":organization_id,"report_version":"25E.1","generated_at":utcnow().isoformat(),
        "forecast_count":db.scalar(select(func.count(TeamForecast.id)).where(TeamForecast.organization_id==organization_id)) or 0,
        "resolved_forecast_count":len(rows),"performance":report,
        "notice":"This report is descriptive research analytics. It does not authorize trading or imply validated model skill."}


@app.get("/api/v1/customer/organizations/{organization_id}/research/risk")
def team_research_risk(organization_id: str, identity=Depends(_customer_session), db: Session=Depends(get_db)):
    _org_member(db, organization_id, identity)
    rows = db.scalars(select(TeamForecast).where(TeamForecast.organization_id == organization_id, TeamForecast.status == "approved")).all()
    categories={}; markets={}
    for row in rows:
        c=categories.setdefault(row.category,{"forecasts":0,"mean_probability":0.0,"high_confidence":0})
        c["forecasts"]+=1; c["mean_probability"]+=row.probability; c["high_confidence"]+=int(row.confidence>=0.8)
        m=markets.setdefault(row.market_id,[]); m.append(row.probability)
    for c in categories.values(): c["mean_probability"]=round(c["mean_probability"]/c["forecasts"],4)
    disagreement={k:round(max(v)-min(v),4) for k,v in markets.items() if len(v)>1}
    return {"organization_id":organization_id,"approved_open_forecasts":len(rows),"categories":categories,
        "high_confidence_forecasts":sum(1 for x in rows if x.confidence>=0.8),
        "markets_with_multiple_forecasts":len(disagreement),"max_probability_disagreement":max(disagreement.values()) if disagreement else 0.0,
        "market_disagreement":disagreement,"notice":"Research concentration indicators only; not a portfolio VaR or a trading risk limit."}


# ---------------------------------------------------------------------------
# Stages 22-25 — institutional intelligence suite.
# All endpoints are organization-scoped, authenticated and audit logged.
# These are analytics/preflight endpoints; none places or signs an order.
# ---------------------------------------------------------------------------
class InstitutionalEvidenceIn(BaseModel):
    source_id: str = Field(min_length=1, max_length=180)
    source_group: str | None = Field(default=None, max_length=180)
    likelihood_ratio: float = Field(gt=0.05, le=20)
    reliability: float = Field(ge=0, le=1)
    freshness: float = Field(default=1, ge=0, le=1)
    provenance: str = Field(default="", max_length=300)

class InstitutionalForecastIn(BaseModel):
    question: str = Field(min_length=3, max_length=500)
    category: str = Field(default="general", max_length=80)
    prior: float = Field(gt=0, lt=1)
    evidence: list[InstitutionalEvidenceIn] = Field(default_factory=list, max_length=50)

class InstitutionalPositionIn(BaseModel):
    market_id: str = Field(min_length=1, max_length=180)
    model_probability: float = Field(gt=0, lt=1)
    market_price: float = Field(gt=0, lt=1)
    notional_usd: float = Field(ge=0, le=100000000)
    risk_group: str | None = Field(default=None, max_length=180)

class InstitutionalPortfolioIn(BaseModel):
    bankroll_usd: float = Field(gt=0, le=1000000000)
    positions: list[InstitutionalPositionIn] = Field(default_factory=list, max_length=500)

class InstitutionalCandidateIn(BaseModel):
    market_id: str = Field(min_length=1, max_length=180)
    model_probability: float = Field(gt=0, lt=1)
    market_price: float = Field(gt=0, lt=1)
    liquidity_usd: float = Field(default=0, ge=0, le=1000000000)
    fee_rate: float = Field(default=0, ge=0, le=.25)
    slippage_rate: float = Field(default=0, ge=0, le=.25)

class InstitutionalOptimizeIn(BaseModel):
    bankroll_usd: float = Field(gt=0, le=1000000000)
    candidates: list[InstitutionalCandidateIn] = Field(default_factory=list, max_length=250)
    kelly_fraction: float = Field(default=.10, gt=0, le=.5)
    max_position_fraction: float = Field(default=.02, gt=0, le=.25)
    max_total_fraction: float = Field(default=.10, gt=0, le=.5)
    min_net_edge: float = Field(default=.02, ge=0, le=.5)

class InstitutionalGateIn(BaseModel):
    market_id: str = Field(min_length=1, max_length=180)
    explicit_order_approval: bool = False


def _institutional_access(organization_id: str, identity, db: Session, write: bool = False):
    if write:
        _require_org_role(db, organization_id, identity, "analyst")
    else:
        _org_member(db, organization_id, identity)

@app.get("/api/v1/customer/organizations/{organization_id}/institutional/overview")
def institutional_overview(organization_id: str, identity=Depends(_customer_session), db: Session=Depends(get_db)):
    _institutional_access(organization_id, identity, db)
    _org_audit(db, organization_id, identity.customer_id, "institutional_intelligence_viewed", details={"release":"25.0.0"})
    db.commit()
    return {"release":"25.0.0", "stages":{"22":"Predictive intelligence and evidence-aware Bayesian updates",
        "23":"Portfolio exposure, concentration and stress analytics",
        "24":"Fractional-Kelly allocation research and constraints",
        "25":"Integrated institutional decision and execution governance"},
        "execution":{"live_trading_enabled":settings.live_trading_enabled,
            "auto_execution_enabled":settings.agent_auto_execution_enabled,
            "default_status":"locked" if not (settings.live_trading_enabled and settings.agent_auto_execution_enabled) else "configuration_enabled_but_not_armed"},
        "model_governance":{"event_specialists_trained":False,"external_data_connected":False,
            "forecast_updates_require_provenance":True,"order_submission_from_these_endpoints":False}}

@app.post("/api/v1/customer/organizations/{organization_id}/institutional/predict")
def institutional_predict(organization_id: str, payload: InstitutionalForecastIn, identity=Depends(_customer_session), db: Session=Depends(get_db)):
    _institutional_access(organization_id, identity, db, write=True)
    result = predictive_update(payload.prior, payload.question, payload.category, [x.model_dump() for x in payload.evidence])
    _org_audit(db, organization_id, identity.customer_id, "institutional_bayesian_update", details={
        "event_type":result["event_type"],"evidence_used":result["evidence_used"],"conflict_status":result["conflict_status"]})
    db.commit()
    return result

@app.post("/api/v1/customer/organizations/{organization_id}/institutional/portfolio-risk")
def institutional_portfolio_risk(organization_id: str, payload: InstitutionalPortfolioIn, identity=Depends(_customer_session), db: Session=Depends(get_db)):
    _institutional_access(organization_id, identity, db, write=True)
    try: result=portfolio_risk([x.model_dump() for x in payload.positions], payload.bankroll_usd)
    except ValueError as exc: raise HTTPException(422, str(exc))
    _org_audit(db, organization_id, identity.customer_id, "institutional_portfolio_risk_calculated", details={
        "positions":len(payload.positions),"gross_notional_usd":result["gross_notional_usd"]})
    db.commit(); return result

@app.post("/api/v1/customer/organizations/{organization_id}/institutional/optimize")
def institutional_optimize(organization_id: str, payload: InstitutionalOptimizeIn, identity=Depends(_customer_session), db: Session=Depends(get_db)):
    _institutional_access(organization_id, identity, db, write=True)
    try: result=optimize_allocations([x.model_dump() for x in payload.candidates], payload.bankroll_usd,
        kelly_fraction=payload.kelly_fraction,max_position_fraction=payload.max_position_fraction,
        max_total_fraction=payload.max_total_fraction,min_net_edge=payload.min_net_edge)
    except ValueError as exc: raise HTTPException(422, str(exc))
    _org_audit(db, organization_id, identity.customer_id, "institutional_allocation_optimized", details={
        "candidate_count":len(payload.candidates),"total_allocation_usd":result["total_allocation_usd"],"execution_authorized":False})
    db.commit(); return result

@app.post("/api/v1/customer/organizations/{organization_id}/institutional/execution-preflight")
def institutional_execution_preflight(organization_id: str, payload: InstitutionalGateIn, identity=Depends(_customer_session), db: Session=Depends(get_db)):
    _require_org_role(db, organization_id, identity, "admin")
    # All readiness signals are read from server-side controls, verified records and telemetry.
    # The caller can only provide the market and a fresh explicit approval acknowledgement.
    control = _agent_control(db)
    worker = db.get(AgentWorkerState, "primary")
    heartbeat = worker.heartbeat_at if worker else None
    if heartbeat and heartbeat.tzinfo is None:
        heartbeat = heartbeat.replace(tzinfo=timezone.utc)
    worker_healthy = bool(worker and worker.status in {"running", "healthy", "ok"} and heartbeat and
        (utcnow() - heartbeat).total_seconds() <= max(60, settings.agent_poll_seconds * 3))
    latest = db.scalars(select(MarketSnapshot).where(MarketSnapshot.market_id == payload.market_id)
        .order_by(MarketSnapshot.observed_at.desc()).limit(1)).first()
    snapshot_age = None
    if latest:
        observed = latest.observed_at.replace(tzinfo=timezone.utc) if latest.observed_at.tzinfo is None else latest.observed_at
        snapshot_age = max(0.0, (utcnow() - observed).total_seconds())
    market_liquid = bool(latest and (latest.liquidity or 0) >= 1000 and snapshot_age is not None and
        snapshot_age <= control.max_data_age_seconds)
    verified = db.execute(select(Prediction, VerifiedPredictionOutcome, VerifiedSettlement).join(
        VerifiedPredictionOutcome, VerifiedPredictionOutcome.prediction_id == Prediction.id).join(
        VerifiedSettlement, VerifiedSettlement.market_id == Prediction.market_id).where(
        VerifiedSettlement.outcome == VerifiedPredictionOutcome.outcome,
        Prediction.created_at <= VerifiedSettlement.resolved_at).order_by(Prediction.created_at)).all()
    validation_records = [{"market_id":p.market_id,"created_at":p.created_at,"outcome":v.outcome,
        "ensemble":p.ensemble,"prior":p.prior} for p,v,_ in verified]
    validation = build_validation_report(validation_records, min_total=settings.agent_quant_validation_min_n)
    validation_ready = bool(validation.get("status") == "evaluated" and validation.get("test_n", 0) >= 20 and
        (validation.get("brier_skill_vs_market_prior") or 0) > 0)
    result = execution_gate(live_trading_enabled=settings.live_trading_enabled,
        auto_execution_enabled=settings.agent_auto_execution_enabled, operator_armed=bool(control.armed and not control.halted),
        kill_switch_active=bool(control.halted), validation_ready=validation_ready,
        worker_healthy=worker_healthy, explicit_order_approval=payload.explicit_order_approval,
        market_liquid=market_liquid, credentials_ready=settings.live_credentials_ready)
    result["server_diagnostics"] = {"agent_halted":control.halted,"agent_armed":control.armed,
        "telemetry_valid":control.telemetry_valid,"worker_status":worker.status if worker else "missing",
        "worker_heartbeat_age_seconds":round((utcnow()-heartbeat).total_seconds(),2) if heartbeat else None,
        "market_id":payload.market_id,"snapshot_age_seconds":round(snapshot_age,2) if snapshot_age is not None else None,
        "snapshot_liquidity_usd":latest.liquidity if latest else None,
        "validation_status":validation.get("status"),"validation_test_n":validation.get("test_n"),
        "brier_skill_vs_market_prior":validation.get("brier_skill_vs_market_prior")}
    # A halted or telemetry-invalid control is always a hard blocker, independently of any derived flags.
    if control.halted or not control.telemetry_valid:
        result["blockers"] = sorted(set(result["blockers"] + ["agent_halted_or_telemetry_invalid"]))
        result["status"] = "blocked"
    _org_audit(db, organization_id, identity.customer_id, "institutional_execution_preflight", details={
        "status":result["status"],"blockers":result["blockers"],"order_submitted":False,
        "market_id":payload.market_id})
    db.commit(); return result

from datetime import datetime
from pydantic import BaseModel, ConfigDict, Field, field_validator

class MarketIn(BaseModel):
    id: str = Field(min_length=1, max_length=160)
    question: str = Field(min_length=1)
    condition_id: str | None = None
    yes_token_id: str | None = None

class SnapshotIn(BaseModel):
    market_id: str
    yes_price: float = Field(gt=0, lt=1)
    no_price: float | None = Field(default=None, gt=0, lt=1)
    volume: float | None = Field(default=None, ge=0)
    liquidity: float | None = Field(default=None, ge=0)
    source: str = "unknown"

class PredictionIn(BaseModel):
    model_config = ConfigDict(populate_by_name=True, extra="allow")
    id: str = Field(min_length=1, max_length=100)
    created_at: datetime = Field(alias="createdAt")
    market_id: str = Field(alias="marketId")
    question: str
    input_snapshot: dict = Field(alias="inputSnapshot")
    prior: float = Field(ge=0, le=1)
    posterior: float = Field(ge=0, le=1)
    ensemble: float = Field(ge=0, le=1)
    dispersion: float = Field(ge=0, le=1)
    models: list[dict] = Field(default_factory=list)
    evidence: list[dict] = Field(default_factory=list)
    versions: list[str] = Field(default_factory=list)
    outcome: int | None = None
    fingerprint: str | None = None

    @field_validator("outcome")
    @classmethod
    def valid_outcome(cls, value):
        if value not in (None, 0, 1): raise ValueError("outcome must be 0, 1 or null")
        return value

class OutcomeIn(BaseModel):
    outcome: int
    resolved_at: datetime | None = None
    @field_validator("outcome")
    @classmethod
    def valid_outcome(cls, value):
        if value not in (0, 1): raise ValueError("outcome must be 0 or 1")
        return value

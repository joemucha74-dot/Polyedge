-- PolyEdge Stage 21: collaborative forecasts, peer review and governance.
CREATE TABLE IF NOT EXISTS team_forecasts (
  id VARCHAR(80) PRIMARY KEY,
  organization_id VARCHAR(80) NOT NULL REFERENCES organizations(id) ON DELETE CASCADE,
  workspace_id VARCHAR(80) REFERENCES organization_workspaces(id) ON DELETE SET NULL,
  author_customer_id VARCHAR(120) NOT NULL,
  title VARCHAR(180) NOT NULL,
  market_id VARCHAR(180) NOT NULL,
  category VARCHAR(80) NOT NULL DEFAULT 'general',
  thesis TEXT NOT NULL,
  probability DOUBLE PRECISION NOT NULL CHECK (probability >= 0 AND probability <= 1),
  confidence DOUBLE PRECISION NOT NULL CHECK (confidence >= 0 AND confidence <= 1),
  horizon VARCHAR(80) NOT NULL DEFAULT 'unspecified',
  evidence JSON NOT NULL DEFAULT '[]'::json,
  status VARCHAR(24) NOT NULL DEFAULT 'submitted',
  resolved_outcome DOUBLE PRECISION,
  brier_score DOUBLE PRECISION,
  resolved_by_customer_id VARCHAR(120),
  resolved_at TIMESTAMPTZ,
  created_at TIMESTAMPTZ NOT NULL DEFAULT NOW(),
  updated_at TIMESTAMPTZ NOT NULL DEFAULT NOW()
);
CREATE INDEX IF NOT EXISTS ix_team_forecasts_org ON team_forecasts(organization_id);
CREATE INDEX IF NOT EXISTS ix_team_forecasts_market ON team_forecasts(market_id);
CREATE INDEX IF NOT EXISTS ix_team_forecasts_status ON team_forecasts(status);
CREATE TABLE IF NOT EXISTS team_forecast_reviews (
  id VARCHAR(80) PRIMARY KEY,
  organization_id VARCHAR(80) NOT NULL REFERENCES organizations(id) ON DELETE CASCADE,
  forecast_id VARCHAR(80) NOT NULL REFERENCES team_forecasts(id) ON DELETE CASCADE,
  reviewer_customer_id VARCHAR(120) NOT NULL,
  verdict VARCHAR(20) NOT NULL CHECK (verdict IN ('support','challenge','abstain')),
  rationale TEXT NOT NULL,
  created_at TIMESTAMPTZ NOT NULL DEFAULT NOW(),
  CONSTRAINT uq_forecast_reviewer UNIQUE(forecast_id, reviewer_customer_id)
);
CREATE INDEX IF NOT EXISTS ix_team_forecast_reviews_org ON team_forecast_reviews(organization_id);
CREATE TABLE IF NOT EXISTS team_forecast_decisions (
  id VARCHAR(80) PRIMARY KEY,
  organization_id VARCHAR(80) NOT NULL REFERENCES organizations(id) ON DELETE CASCADE,
  forecast_id VARCHAR(80) NOT NULL REFERENCES team_forecasts(id) ON DELETE CASCADE,
  decided_by_customer_id VARCHAR(120) NOT NULL,
  decision VARCHAR(20) NOT NULL CHECK (decision IN ('approved','rejected')),
  rationale TEXT NOT NULL DEFAULT '',
  created_at TIMESTAMPTZ NOT NULL DEFAULT NOW()
);
CREATE INDEX IF NOT EXISTS ix_team_forecast_decisions_org ON team_forecast_decisions(organization_id);

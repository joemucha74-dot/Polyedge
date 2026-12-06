-- PolyEdge Stage 19 additive migration for existing PostgreSQL deployments.
-- Take a database backup before applying. New installations use Base.metadata.create_all.
CREATE TABLE IF NOT EXISTS customer_auth_challenges (
  id VARCHAR(80) PRIMARY KEY,
  customer_id VARCHAR(120) NOT NULL,
  purpose VARCHAR(30) NOT NULL,
  token_hash VARCHAR(64) NOT NULL UNIQUE,
  expires_at TIMESTAMPTZ NOT NULL,
  used_at TIMESTAMPTZ NULL,
  created_at TIMESTAMPTZ NOT NULL DEFAULT NOW()
);
CREATE INDEX IF NOT EXISTS ix_customer_auth_challenges_customer_id ON customer_auth_challenges(customer_id);
CREATE INDEX IF NOT EXISTS ix_customer_auth_challenges_purpose ON customer_auth_challenges(purpose);

CREATE TABLE IF NOT EXISTS customer_sessions (
  id VARCHAR(80) PRIMARY KEY,
  customer_id VARCHAR(120) NOT NULL,
  created_at TIMESTAMPTZ NOT NULL DEFAULT NOW(),
  expires_at TIMESTAMPTZ NOT NULL,
  last_seen_at TIMESTAMPTZ NOT NULL DEFAULT NOW(),
  revoked_at TIMESTAMPTZ NULL,
  user_agent VARCHAR(300) NULL
);
CREATE INDEX IF NOT EXISTS ix_customer_sessions_customer_id ON customer_sessions(customer_id);

CREATE TABLE IF NOT EXISTS customer_auth_attempts (
  id SERIAL PRIMARY KEY,
  email_hash VARCHAR(64) NOT NULL,
  attempted_at TIMESTAMPTZ NOT NULL DEFAULT NOW(),
  succeeded BOOLEAN NOT NULL DEFAULT FALSE
);
CREATE INDEX IF NOT EXISTS ix_customer_auth_attempts_email_hash ON customer_auth_attempts(email_hash);
CREATE INDEX IF NOT EXISTS ix_customer_auth_attempts_attempted_at ON customer_auth_attempts(attempted_at);

CREATE TABLE IF NOT EXISTS customer_audit_events (
  id SERIAL PRIMARY KEY,
  customer_id VARCHAR(120) NOT NULL,
  event_type VARCHAR(60) NOT NULL,
  details JSON NOT NULL DEFAULT '{}'::json,
  created_at TIMESTAMPTZ NOT NULL DEFAULT NOW()
);
CREATE INDEX IF NOT EXISTS ix_customer_audit_events_customer_id ON customer_audit_events(customer_id);
CREATE INDEX IF NOT EXISTS ix_customer_audit_events_created_at ON customer_audit_events(created_at);

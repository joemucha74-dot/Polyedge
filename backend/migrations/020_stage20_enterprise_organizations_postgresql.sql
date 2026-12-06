-- PolyEdge Stage 20: tenant-scoped enterprise organizations and RBAC
CREATE TABLE IF NOT EXISTS organizations (
    id VARCHAR(80) PRIMARY KEY,
    name VARCHAR(140) NOT NULL,
    slug VARCHAR(160) NOT NULL UNIQUE,
    created_by_customer_id VARCHAR(120) NOT NULL,
    created_at TIMESTAMPTZ NOT NULL DEFAULT NOW(),
    updated_at TIMESTAMPTZ NOT NULL DEFAULT NOW()
);
CREATE INDEX IF NOT EXISTS ix_organizations_slug ON organizations(slug);
CREATE INDEX IF NOT EXISTS ix_organizations_created_by_customer_id ON organizations(created_by_customer_id);

CREATE TABLE IF NOT EXISTS organization_memberships (
    id VARCHAR(80) PRIMARY KEY,
    organization_id VARCHAR(80) NOT NULL REFERENCES organizations(id) ON DELETE CASCADE,
    customer_id VARCHAR(120) NOT NULL,
    role VARCHAR(24) NOT NULL CHECK (role IN ('owner','admin','analyst','read_only')),
    joined_at TIMESTAMPTZ NOT NULL DEFAULT NOW(),
    CONSTRAINT uq_org_member UNIQUE (organization_id, customer_id)
);
CREATE INDEX IF NOT EXISTS ix_organization_memberships_organization_id ON organization_memberships(organization_id);
CREATE INDEX IF NOT EXISTS ix_organization_memberships_customer_id ON organization_memberships(customer_id);

CREATE TABLE IF NOT EXISTS organization_invitations (
    id VARCHAR(80) PRIMARY KEY,
    organization_id VARCHAR(80) NOT NULL REFERENCES organizations(id) ON DELETE CASCADE,
    email VARCHAR(254) NOT NULL,
    role VARCHAR(24) NOT NULL CHECK (role IN ('admin','analyst','read_only')),
    token_hash VARCHAR(64) NOT NULL UNIQUE,
    invited_by_customer_id VARCHAR(120) NOT NULL,
    expires_at TIMESTAMPTZ NOT NULL,
    accepted_at TIMESTAMPTZ,
    revoked_at TIMESTAMPTZ,
    created_at TIMESTAMPTZ NOT NULL DEFAULT NOW()
);
CREATE INDEX IF NOT EXISTS ix_organization_invitations_organization_id ON organization_invitations(organization_id);
CREATE INDEX IF NOT EXISTS ix_organization_invitations_email ON organization_invitations(email);

CREATE TABLE IF NOT EXISTS organization_workspaces (
    id VARCHAR(80) PRIMARY KEY,
    organization_id VARCHAR(80) NOT NULL REFERENCES organizations(id) ON DELETE CASCADE,
    name VARCHAR(140) NOT NULL,
    description TEXT NOT NULL DEFAULT '',
    content JSONB NOT NULL DEFAULT '{}'::jsonb,
    created_by_customer_id VARCHAR(120) NOT NULL,
    updated_by_customer_id VARCHAR(120) NOT NULL,
    created_at TIMESTAMPTZ NOT NULL DEFAULT NOW(),
    updated_at TIMESTAMPTZ NOT NULL DEFAULT NOW()
);
CREATE INDEX IF NOT EXISTS ix_organization_workspaces_organization_id ON organization_workspaces(organization_id);

CREATE TABLE IF NOT EXISTS organization_audit_events (
    id BIGSERIAL PRIMARY KEY,
    organization_id VARCHAR(80) NOT NULL REFERENCES organizations(id) ON DELETE CASCADE,
    actor_customer_id VARCHAR(120) NOT NULL,
    event_type VARCHAR(60) NOT NULL,
    target_customer_id VARCHAR(120),
    details JSONB NOT NULL DEFAULT '{}'::jsonb,
    created_at TIMESTAMPTZ NOT NULL DEFAULT NOW()
);
CREATE INDEX IF NOT EXISTS ix_organization_audit_events_organization_id ON organization_audit_events(organization_id);
CREATE INDEX IF NOT EXISTS ix_organization_audit_events_created_at ON organization_audit_events(created_at);

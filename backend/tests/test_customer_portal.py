from fastapi.testclient import TestClient
from app.main import app


def test_customer_registration_login_portal_and_key_lifecycle():
    with TestClient(app) as client:
        email = 'stage18-customer@example.com'
        created = client.post('/api/v1/customer/auth/register', json={
            'email': email, 'password': 'Strong-Stage18-Passphrase!', 'display_name': 'Stage 18 User'
        })
        assert created.status_code == 200, created.text
        body = created.json()
        assert body['plan_id'] == 'free'
        assert body['api_key'] is None
        verify = client.post('/api/v1/customer/auth/verification/request', headers={'Authorization': f"Bearer {body['access_token']}"})
        assert verify.status_code == 200
        assert client.post('/api/v1/customer/auth/verification/confirm', json={'token': verify.json()['token']}).status_code == 200
        token = body['access_token']
        headers = {'Authorization': f'Bearer {token}'}

        portal = client.get('/api/v1/customer/portal', headers=headers)
        assert portal.status_code == 200, portal.text
        assert portal.json()['profile']['email'] == email
        assert portal.json()['subscription']['plan_id'] == 'free'
        assert len(portal.json()['api_keys']) == 0

        login = client.post('/api/v1/customer/auth/login', json={
            'email': email, 'password': 'Strong-Stage18-Passphrase!'
        })
        assert login.status_code == 200
        assert client.post('/api/v1/customer/auth/login', json={
            'email': email, 'password': 'wrong-password'
        }).status_code == 401

        issued = client.post('/api/v1/customer/api-keys', headers=headers, json={'label': 'CI key'})
        assert issued.status_code == 200, issued.text
        assert issued.json()['api_key'].startswith('pe_live_')
        assert client.delete('/api/v1/customer/api-keys/' + issued.json()['id'], headers=headers).status_code == 200
        assert client.get('/api/v1/customer/usage', headers=headers).status_code == 200


def test_customer_registration_rejects_weak_password_and_duplicate_email():
    with TestClient(app) as client:
        email = 'stage18-duplicate@example.com'
        weak = client.post('/api/v1/customer/auth/register', json={
            'email': email, 'password': 'short', 'display_name': 'Test'
        })
        assert weak.status_code == 422
        payload = {'email': email, 'password': 'Another-Strong-Password-123!', 'display_name': 'Test'}
        assert client.post('/api/v1/customer/auth/register', json=payload).status_code == 200
        assert client.post('/api/v1/customer/auth/register', json=payload).status_code == 409


def test_stage19_verification_password_reset_and_session_revocation():
    with TestClient(app) as client:
        created = client.post('/api/v1/customer/auth/register', json={
            'email': 'stage19-security@example.com',
            'password': 'Stage19-Secure-Passphrase!2026',
            'display_name': 'Security Test'
        })
        assert created.status_code == 200, created.text
        token = created.json()['access_token']
        headers = {'Authorization': f'Bearer {token}'}
        assert client.post('/api/v1/customer/api-keys', headers=headers, json={'label': 'Blocked before verification'}).status_code == 403

        requested = client.post('/api/v1/customer/auth/verification/request', headers=headers)
        assert requested.status_code == 200, requested.text
        verify_token = requested.json()['token']
        verified = client.post('/api/v1/customer/auth/verification/confirm', json={'token': verify_token})
        assert verified.status_code == 200 and verified.json()['verified'] is True
        assert client.post('/api/v1/customer/auth/verification/confirm', json={'token': verify_token}).status_code == 400

        sessions = client.get('/api/v1/customer/sessions', headers=headers)
        assert sessions.status_code == 200 and len(sessions.json()['sessions']) >= 1

        reset_request = client.post('/api/v1/customer/auth/password-reset/request', json={'email': 'stage19-security@example.com'})
        assert reset_request.status_code == 200
        reset_token = reset_request.json()['development_token']
        reset = client.post('/api/v1/customer/auth/password-reset/confirm', json={
            'token': reset_token, 'new_password': 'Stage19-New-Secure-Passphrase!2026'
        })
        assert reset.status_code == 200 and reset.json()['sessions_revoked'] is True
        assert client.get('/api/v1/customer/portal', headers=headers).status_code == 401
        login = client.post('/api/v1/customer/auth/login', json={
            'email': 'stage19-security@example.com',
            'password': 'Stage19-New-Secure-Passphrase!2026'
        })
        assert login.status_code == 200
        assert client.get('/api/v1/customer/security/audit', headers={
            'Authorization': f"Bearer {login.json()['access_token']}"
        }).status_code == 200


def test_stage19_login_throttle_after_ten_failures():
    with TestClient(app) as client:
        email = 'stage19-throttle@example.com'
        client.post('/api/v1/customer/auth/register', json={
            'email': email, 'password': 'Strong-Stage19-Passphrase!2026', 'display_name': 'Throttle'
        })
        for _ in range(10):
            response = client.post('/api/v1/customer/auth/login', json={'email': email, 'password': 'wrong-password'})
            assert response.status_code == 401
        blocked = client.post('/api/v1/customer/auth/login', json={'email': email, 'password': 'Strong-Stage19-Passphrase!2026'})
        assert blocked.status_code == 429


def _register_and_verify(client, email, name):
    created = client.post('/api/v1/customer/auth/register', json={
        'email': email, 'password': 'Stage20-Strong-Passphrase!2026', 'display_name': name
    })
    assert created.status_code == 200, created.text
    token = created.json()['access_token']
    headers = {'Authorization': f'Bearer {token}'}
    challenge = client.post('/api/v1/customer/auth/verification/request', headers=headers)
    assert challenge.status_code == 200, challenge.text
    verified = client.post('/api/v1/customer/auth/verification/confirm', json={'token': challenge.json()['token']})
    assert verified.status_code == 200, verified.text
    return headers


def test_stage20_organization_invitation_roles_and_tenant_isolation():
    with TestClient(app) as client:
        owner = _register_and_verify(client, 'stage20-owner@example.com', 'Owner')
        analyst = _register_and_verify(client, 'stage20-analyst@example.com', 'Analyst')
        outsider = _register_and_verify(client, 'stage20-outsider@example.com', 'Outsider')

        created = client.post('/api/v1/customer/organizations', headers=owner, json={'name':'Northstar Research','slug':'northstar-research'})
        assert created.status_code == 201, created.text
        org_id = created.json()['id']
        assert created.json()['role'] == 'owner'
        assert client.get('/api/v1/customer/organizations', headers=outsider).json()['organizations'] == []
        assert client.get(f'/api/v1/customer/organizations/{org_id}', headers=outsider).status_code == 404

        invite = client.post(f'/api/v1/customer/organizations/{org_id}/invitations', headers=owner,
                             json={'email':'stage20-analyst@example.com','role':'analyst'})
        assert invite.status_code == 200, invite.text
        token = invite.json()['token']
        assert client.post('/api/v1/customer/organizations/invitations/accept', headers=analyst, json={'token':token}).status_code == 200
        assert client.post('/api/v1/customer/organizations/invitations/accept', headers=analyst, json={'token':token}).status_code == 400

        ws = client.post(f'/api/v1/customer/organizations/{org_id}/workspaces', headers=analyst,
                         json={'name':'NBA Research','description':'Shared event notes','content':{'market_ids':['mkt-1']}})
        assert ws.status_code == 201, ws.text
        assert client.get(f'/api/v1/customer/organizations/{org_id}/workspaces', headers=outsider).status_code == 404
        assert client.get(f'/api/v1/customer/organizations/{org_id}/workspaces', headers=analyst).json()['workspaces'][0]['content']['market_ids'] == ['mkt-1']

        forbidden = client.post(f'/api/v1/customer/organizations/{org_id}/invitations', headers=analyst,
                                json={'email':'stage20-outsider@example.com','role':'read_only'})
        assert forbidden.status_code == 403
        analyst_id = next(m['customer_id'] for m in client.get('/api/v1/customer/organizations/'+org_id+'/members',headers=owner).json()['members'] if m['email'] == 'stage20-analyst@example.com')
        changed = client.patch(f'/api/v1/customer/organizations/{org_id}/members/{analyst_id}', headers=owner, json={'role':'read_only'})
        assert changed.status_code == 200 and changed.json()['role'] == 'read_only'
        assert client.post(f'/api/v1/customer/organizations/{org_id}/workspaces', headers=analyst, json={'name':'Denied write','content':{}}).status_code == 403
        invitations = client.get(f'/api/v1/customer/organizations/{org_id}/invitations', headers=owner)
        assert invitations.status_code == 200
        assert client.get(f'/api/v1/customer/organizations/{org_id}/audit', headers=owner).status_code == 200


def test_stage20_read_only_role_cannot_write_shared_workspace():
    with TestClient(app) as client:
        owner = _register_and_verify(client, 'stage20-ro-owner@example.com', 'Owner')
        reader = _register_and_verify(client, 'stage20-reader@example.com', 'Reader')
        org = client.post('/api/v1/customer/organizations', headers=owner, json={'name':'Read Only Lab','slug':'read-only-lab'}).json()
        inv = client.post(f"/api/v1/customer/organizations/{org['id']}/invitations", headers=owner,
                          json={'email':'stage20-reader@example.com','role':'read_only'}).json()
        assert client.post('/api/v1/customer/organizations/invitations/accept', headers=reader, json={'token':inv['token']}).status_code == 200
        assert client.post(f"/api/v1/customer/organizations/{org['id']}/workspaces", headers=reader,
                           json={'name':'Should Fail','content':{}}).status_code == 403
        assert client.get(f"/api/v1/customer/organizations/{org['id']}/workspaces", headers=reader).status_code == 200


def test_stage21_peer_review_approval_resolution_performance_and_risk():
    with TestClient(app) as client:
        owner = _register_and_verify(client, 'stage21-owner@example.com', 'Stage 21 Owner')
        analyst = _register_and_verify(client, 'stage21-analyst@example.com', 'Stage 21 Analyst')
        outsider = _register_and_verify(client, 'stage21-outsider@example.com', 'Stage 21 Outsider')
        org = client.post('/api/v1/customer/organizations', headers=owner,
                          json={'name':'Stage 21 Lab','slug':'stage21-lab'}).json()
        oid = org['id']
        invitation = client.post(f'/api/v1/customer/organizations/{oid}/invitations', headers=owner,
                                 json={'email':'stage21-analyst@example.com','role':'analyst'}).json()
        assert client.post('/api/v1/customer/organizations/invitations/accept', headers=analyst,
                           json={'token':invitation['token']}).status_code == 200
        payload = {'title':'NBA championship probability','market_id':'nba-championship-2027',
                   'category':'sports','thesis':'The team has a strong defensive profile and favorable remaining schedule.',
                   'probability':0.64,'confidence':0.78,'horizon':'season','evidence':[{'source':'internal-model','weight':0.8}]}
        created = client.post(f'/api/v1/customer/organizations/{oid}/research/forecasts', headers=analyst, json=payload)
        assert created.status_code == 201, created.text
        fid = created.json()['id']
        assert created.json()['status'] == 'in_review'
        assert client.post(f'/api/v1/customer/organizations/{oid}/research/forecasts/{fid}/reviews',
                           headers=analyst, json={'verdict':'support','rationale':'Self-review should be blocked because it is not independent.'}).status_code == 403
        assert client.get(f'/api/v1/customer/organizations/{oid}/research/forecasts', headers=outsider).status_code == 404
        assert client.post(f'/api/v1/customer/organizations/{oid}/research/forecasts/{fid}/decision', headers=owner,
                           json={'decision':'approved','rationale':'Premature approval'}).status_code == 409
        review = client.post(f'/api/v1/customer/organizations/{oid}/research/forecasts/{fid}/reviews', headers=owner,
                            json={'verdict':'challenge','rationale':'Please examine the injury assumptions and uncertainty around the schedule.'})
        assert review.status_code == 201, review.text
        decision = client.post(f'/api/v1/customer/organizations/{oid}/research/forecasts/{fid}/decision', headers=owner,
                               json={'decision':'approved','rationale':'Independent review completed.'})
        assert decision.status_code == 200 and decision.json()['status'] == 'approved'
        resolved = client.post(f'/api/v1/customer/organizations/{oid}/research/forecasts/{fid}/resolve', headers=owner,
                               json={'outcome':1,'rationale':'Official season result confirmed from an approved source.'})
        assert resolved.status_code == 200
        assert abs(resolved.json()['brier_score'] - 0.1296) < 1e-8
        perf = client.get(f'/api/v1/customer/organizations/{oid}/research/performance', headers=analyst)
        assert perf.status_code == 200 and perf.json()['resolved_count'] == 1
        assert perf.json()['contributors'][0]['resolved_forecasts'] == 1
        risk = client.get(f'/api/v1/customer/organizations/{oid}/research/risk', headers=analyst)
        assert risk.status_code == 200 and risk.json()['approved_open_forecasts'] == 0


def test_stage21_read_only_cannot_submit_or_review_forecasts():
    with TestClient(app) as client:
        owner = _register_and_verify(client, 'stage21-reader-owner@example.com', 'Owner')
        reader = _register_and_verify(client, 'stage21-reader@example.com', 'Reader')
        org = client.post('/api/v1/customer/organizations', headers=owner,
                          json={'name':'Reader Lab','slug':'stage21-reader-lab'}).json()
        inv = client.post(f"/api/v1/customer/organizations/{org['id']}/invitations", headers=owner,
                          json={'email':'stage21-reader@example.com','role':'read_only'}).json()
        assert client.post('/api/v1/customer/organizations/invitations/accept', headers=reader,
                           json={'token':inv['token']}).status_code == 200
        denied = client.post(f"/api/v1/customer/organizations/{org['id']}/research/forecasts", headers=reader,
            json={'title':'Test forecast','market_id':'market-123','thesis':'A sufficiently long thesis for the validation rule.',
                  'probability':0.5,'confidence':0.5})
        assert denied.status_code == 403
        assert client.get(f"/api/v1/customer/organizations/{org['id']}/research/forecasts", headers=reader).status_code == 200

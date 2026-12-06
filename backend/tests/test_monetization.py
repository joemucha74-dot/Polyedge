import os
os.environ.setdefault('DATABASE_URL','sqlite:////tmp/polyedge_stage17_tests.db')
os.environ.setdefault('AGENT_ADMIN_KEY','stage17-test-admin-key')
from fastapi.testclient import TestClient
from app.main import app
from app.database import Base, engine


def setup_function():
    Base.metadata.drop_all(bind=engine)
    Base.metadata.create_all(bind=engine)


def test_plans_are_public_and_checkout_is_not_falsely_enabled():
    with TestClient(app) as client:
        r=client.get('/api/v1/monetization/plans')
        assert r.status_code==200
        data=r.json()
        assert set(data['plans'])=={'free','pro','desk','enterprise'}
        assert data['billing_enabled'] is False


def test_subscription_and_api_key_provisioning_then_metered_access():
    with TestClient(app) as client:
        headers={'X-PolyEdge-Admin-Key':'stage17-test-admin-key'}
        sub=client.post('/api/v1/monetization/admin/subscriptions',headers=headers,json={'customer_id':'cust_001','email':'test@example.com','plan_id':'pro','status':'active'})
        assert sub.status_code==200, sub.text
        issued=client.post('/api/v1/monetization/admin/api-keys',headers=headers,json={'customer_id':'cust_001','label':'test key'})
        assert issued.status_code==200, issued.text
        secret=issued.json()['api_key']
        assert secret.startswith('pe_live_')
        account=client.get('/api/v1/customer/account',headers={'X-PolyEdge-API-Key':secret})
        assert account.status_code==200, account.text
        assert account.json()['plan_id']=='pro'
        assert account.json()['monthly_requests_used']==1
        markets=client.get('/api/v1/customer/markets',headers={'X-PolyEdge-API-Key':secret})
        assert markets.status_code==200
        usage=client.get('/api/v1/monetization/admin/usage',headers=headers)
        assert usage.status_code==200
        assert usage.json()['customers'][0]['requests']==2


def test_customer_api_rejects_missing_or_invalid_key():
    with TestClient(app) as client:
        assert client.get('/api/v1/customer/account').status_code==401
        assert client.get('/api/v1/customer/account',headers={'X-PolyEdge-API-Key':'bad'}).status_code==401


def test_key_issuance_requires_active_subscription():
    with TestClient(app) as client:
        r=client.post('/api/v1/monetization/admin/api-keys',headers={'X-PolyEdge-Admin-Key':'stage17-test-admin-key'},json={'customer_id':'unknown','label':'x'})
        assert r.status_code==409


def test_checkout_fails_closed_when_provider_is_not_configured():
    with TestClient(app) as client:
        r=client.post('/api/v1/billing/checkout',json={'customer_id':'cust_002','email':'buyer@example.com','plan_id':'pro'})
        assert r.status_code==503
        assert 'disabled' in r.json()['detail'].lower()


def test_flutterwave_webhook_rejects_invalid_signature():
    from app.config import settings
    old=(settings.billing_provider,settings.billing_secret_key,settings.billing_webhook_secret,settings.billing_payment_plans_json)
    settings.billing_provider='flutterwave'; settings.billing_secret_key='test-secret'; settings.billing_webhook_secret='expected-hash'; settings.billing_payment_plans_json='{"pro":"12345","desk":"12346"}'
    try:
        with TestClient(app) as client:
            r=client.post('/api/v1/billing/webhooks/flutterwave',headers={'verif-hash':'wrong'},json={'event':'charge.completed','data':{'id':1,'tx_ref':'abc'}})
            assert r.status_code==401
    finally:
        settings.billing_provider,settings.billing_secret_key,settings.billing_webhook_secret,settings.billing_payment_plans_json=old


def test_verified_flutterwave_payment_activates_subscription_once(monkeypatch):
    import asyncio
    from app.config import settings
    from app import main
    from app.database import SessionLocal
    from app.models import BillingInvoice, CustomerSubscription
    old=(settings.billing_provider,settings.billing_secret_key,settings.billing_webhook_secret,settings.billing_currency,settings.billing_payment_plans_json)
    settings.billing_provider='flutterwave'; settings.billing_secret_key='test-secret'; settings.billing_webhook_secret='expected-hash'; settings.billing_currency='USD'; settings.billing_payment_plans_json='{"pro":"12345","desk":"12346"}'
    async def verified(_):
        return {'status':'successful','tx_ref':'tx-polyedge-001','amount':29,'currency':'USD','meta':{'customer_id':'cust_pay_1','plan_id':'pro'},'customer':{'email':'pay@example.com','id':42}}
    monkeypatch.setattr(main,'_flutterwave_verify_transaction',verified)
    payload={'id':'evt-polyedge-001','event':'charge.completed','data':{'id':123,'tx_ref':'tx-polyedge-001','status':'successful'}}
    try:
        with TestClient(app) as client:
            first=client.post('/api/v1/billing/webhooks/flutterwave',headers={'verif-hash':'expected-hash'},json=payload)
            assert first.status_code==200, first.text
            assert first.json()['subscription_status']=='active'
            second=client.post('/api/v1/billing/webhooks/flutterwave',headers={'verif-hash':'expected-hash'},json=payload)
            assert second.status_code==200 and second.json()['duplicate'] is True
        with SessionLocal() as db:
            assert db.query(CustomerSubscription).filter_by(customer_id='cust_pay_1',status='active').count()==1
            assert db.query(BillingInvoice).filter_by(provider_reference='tx-polyedge-001').count()==1
    finally:
        settings.billing_provider,settings.billing_secret_key,settings.billing_webhook_secret,settings.billing_currency,settings.billing_payment_plans_json=old


def test_checkout_returns_provider_hosted_url_when_configured(monkeypatch):
    from app.config import settings
    from app import main
    old=(settings.billing_provider,settings.billing_secret_key,settings.billing_webhook_secret,settings.billing_payment_plans_json)
    settings.billing_provider='flutterwave'; settings.billing_secret_key='sandbox-secret'; settings.billing_webhook_secret='sandbox-hash'; settings.billing_payment_plans_json='{"pro":"12345","desk":"12346"}'
    async def fake_create(payload):
        assert payload['amount']==29
        assert payload['currency']=='USD'
        assert payload['meta']=={'customer_id':'cust_checkout_1','plan_id':'pro'}
        assert payload['payment_plan']==12345
        return 'https://checkout.flutterwave.com/test-session'
    monkeypatch.setattr(main,'_flutterwave_create_checkout',fake_create)
    try:
        with TestClient(app) as client:
            r=client.post('/api/v1/billing/checkout',json={'customer_id':'cust_checkout_1','email':'checkout@example.com','plan_id':'pro'})
            assert r.status_code==200, r.text
            assert r.json()['checkout_url'].startswith('https://checkout.flutterwave.com/')
            assert r.json()['status']=='pending'
    finally:
        settings.billing_provider,settings.billing_secret_key,settings.billing_webhook_secret,settings.billing_payment_plans_json=old


def test_non_usd_checkout_requires_explicit_price_mapping():
    from app.config import settings
    from app import main
    old=(settings.billing_currency,settings.billing_prices_json)
    settings.billing_currency='KES'; settings.billing_prices_json='{}'
    try:
        assert main._plan_amount('pro') is None
    finally:
        settings.billing_currency,settings.billing_prices_json=old

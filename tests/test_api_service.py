"""Integration tests for FastAPI B2B multi-tenant POS API, auth, caching, worker, and isolation."""

from __future__ import annotations

import json
import os
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from api.config import Settings
from api.main import create_app
from api.worker import process_one_job, retrain_stale_tenants
from src_code.data_loader import DEFAULT_DATASET_DIR

ADMIN_SECRET = "test-admin-secret"


@pytest.fixture()
def api_client(tmp_path: Path):
    """Create an isolated FastAPI test client (uses TEST_DATABASE_URL if set, else temp DB)."""
    db_url = os.getenv("TEST_DATABASE_URL") or f"sqlite:///{(tmp_path / 'test.db').as_posix()}"
    settings = Settings(
        database_url=db_url,
        redis_url=None,
        artifact_dir=tmp_path / "artifacts",
        admin_secret=ADMIN_SECRET,
        cache_ttl_seconds=60,
    )
    app = create_app(settings)
    with TestClient(app) as client:
        yield client


def _provision_tenant(
    client: TestClient, tenant_id: str, name: str, rate_limit_per_min: int = 120
) -> dict:
    resp = client.post(
        "/v1/admin/tenants",
        headers={"X-Admin-Secret": ADMIN_SECRET},
        json={
            "tenant_id": tenant_id,
            "name": name,
            "plan": "starter",
            "rate_limit_per_min": rate_limit_per_min,
        },
    )
    assert resp.status_code == 201, resp.text
    return resp.json()


def test_health_and_metrics_with_request_id(api_client: TestClient) -> None:
    res = api_client.get("/health")
    assert res.status_code == 200
    assert "X-Request-ID" in res.headers
    body = res.json()
    assert body["status"] == "ok"

    m = api_client.get("/metrics")
    assert m.status_code == 200
    assert m.json()["total_requests"] >= 1

    sb = api_client.get("/sandbox")
    assert sb.status_code == 200
    assert "POS Menu Recommender" in sb.text
    assert "Quadra" in sb.text

    logo = api_client.get("/logo.svg")
    assert logo.status_code == 200
    assert "image/svg+xml" in logo.headers.get("content-type", "")


def test_api_key_auth_revocation_and_rate_limit(api_client: TestClient) -> None:
    # Missing API key -> 401
    assert api_client.get("/v1/items").status_code == 401
    # Invalid API key -> 401
    assert api_client.get("/v1/items", headers={"X-API-Key": "pos_live_bogus"}).status_code == 401
    # Wrong admin secret -> 401
    assert (
        api_client.post(
            "/v1/admin/tenants",
            headers={"X-Admin-Secret": "wrong"},
            json={"tenant_id": "bad", "name": "Bad"},
        ).status_code
        == 401
    )

    # Low rate-limit tenant: 2 requests/min allowed, 3rd returns 429
    t = _provision_tenant(api_client, "rate_cafe", "Rate Cafe", rate_limit_per_min=2)
    headers = {"X-API-Key": t["api_key"]}
    assert api_client.get("/v1/items", headers=headers).status_code == 200
    assert api_client.get("/v1/items", headers=headers).status_code == 200
    assert api_client.get("/v1/items", headers=headers).status_code == 429

    # Key revocation -> 403
    t2 = _provision_tenant(api_client, "revoke_cafe", "Revoke Cafe")
    h2 = {"X-API-Key": t2["api_key"]}
    assert api_client.get("/v1/items", headers=h2).status_code == 200
    rev = api_client.delete(
        f"/v1/admin/keys/{t2['key_id']}", headers={"X-Admin-Secret": ADMIN_SECRET}
    )
    assert rev.status_code == 204
    assert api_client.get("/v1/items", headers=h2).status_code == 403


def test_full_pos_lifecycle_train_recommend_cache_and_analytics(api_client: TestClient) -> None:
    sample = json.loads((DEFAULT_DATASET_DIR / "sample_pos_cafe.json").read_text(encoding="utf-8"))
    tenant = _provision_tenant(api_client, "kopi_nusantara", sample["tenant_name"])
    headers = {"X-API-Key": tenant["api_key"]}

    # 1. Upsert menu items & customer profiles
    r_items = api_client.post("/v1/items/upsert", headers=headers, json={"items": sample["items"]})
    assert r_items.status_code == 200
    assert r_items.json()["processed"] == len(sample["items"])

    r_users = api_client.post("/v1/users/upsert", headers=headers, json={"users": sample["users"]})
    assert r_users.status_code == 200
    assert r_users.json()["processed"] == len(sample["users"])

    # 2. Recommend BEFORE training -> cold_start_fallback must still work cleanly
    pre = api_client.post(
        "/v1/recommend",
        headers=headers,
        json={"cart_item_ids": ["M01"], "top_n": 3},
    )
    assert pre.status_code == 200
    assert pre.json()["model_mode"] == "cold_start_fallback"
    assert len(pre.json()["recommendations"]) == 3

    # 3. Record POS transactions & train model
    r_int = api_client.post(
        "/v1/interactions", headers=headers, json={"interactions": sample["interactions"]}
    )
    assert r_int.status_code == 200
    assert r_int.json()["processed"] == len(sample["interactions"])

    tr = api_client.post("/v1/model/train", headers=headers)
    assert tr.status_code == 200
    run_info = tr.json()
    assert run_info["status"] == "completed"
    assert run_info["metrics"]["n_items"] == len(sample["items"])

    # 4. Walk-in customer with M01 in cart -> recommends Butter Croissant (M05), excludes M01 & M15
    req_payload = {"cart_item_ids": ["M01"], "meal_slot": "morning", "top_n": 5}
    rec1 = api_client.post("/v1/recommend", headers=headers, json=req_payload)
    assert rec1.status_code == 200
    body1 = rec1.json()
    assert body1["cached"] is False
    assert body1["model_mode"] == "basket_pairing"
    rec_ids = [r["item_id"] for r in body1["recommendations"]]
    assert "M01" not in rec_ids
    assert "M15" not in rec_ids
    assert "M05" in rec_ids[:2]

    # 5. Identical request hits cache
    rec2 = api_client.post("/v1/recommend", headers=headers, json=req_payload)
    assert rec2.status_code == 200
    assert rec2.json()["cached"] is True

    # 6. Marking M05 sold-out invalidates cache and removes M05 immediately
    m05 = next(x for x in sample["items"] if x["item_id"] == "M05")
    sold_out_m05 = {**m05, "available": False}
    api_client.post("/v1/items/upsert", headers=headers, json={"items": [sold_out_m05]})
    rec3 = api_client.post("/v1/recommend", headers=headers, json=req_payload)
    assert rec3.json()["cached"] is False
    assert "M05" not in [r["item_id"] for r in rec3.json()["recommendations"]]

    # 7. Record conversion feedback and verify analytics summary
    rec_id = body1["recommendation_id"]
    top_item = body1["recommendations"][0]["item_id"]
    for action in ("impression", "click", "add_to_cart", "order"):
        fb = api_client.post(
            "/v1/feedback",
            headers=headers,
            json={"recommendation_id": rec_id, "item_id": top_item, "action": action},
        )
        assert fb.status_code == 200

    analytics = api_client.get("/v1/analytics/summary", headers=headers).json()
    assert analytics["total_recommendations"] >= 4
    assert analytics["impressions"] == 1
    assert analytics["clicks"] == 1
    assert analytics["orders"] == 1
    assert analytics["ctr"] == 1.0
    assert analytics["conversion_rate"] == 1.0
    assert analytics["active_run_id"] == run_info["run_id"]


def test_async_training_and_worker_execution(api_client: TestClient) -> None:
    tenant = _provision_tenant(api_client, "async_bistro", "Async Bistro")
    headers = {"X-API-Key": tenant["api_key"]}
    api_client.post(
        "/v1/items/upsert",
        headers=headers,
        json={
            "items": [
                {"item_id": "B1", "name": "Burger", "categories": ["main"], "price": 45000},
                {"item_id": "B2", "name": "Fries", "categories": ["snack"], "price": 20000},
            ]
        },
    )

    # Async endpoint returns HTTP 202 and completes in background task
    resp = api_client.post("/v1/model/train?async_mode=true", headers=headers)
    assert resp.status_code == 202
    run_id = resp.json()["run_id"]

    job = api_client.get(f"/v1/model/jobs/{run_id}", headers=headers)
    assert job.status_code == 200
    assert job.json()["status"] == "completed"

    # Also verify standalone queue worker helper directly
    app = api_client.app
    db = app.state.session_factory()
    try:
        run2 = app.state.service.create_train_run(db, tenant["tenant_id"])
    finally:
        db.close()
    app.state.cache.enqueue_train_job({"tenant_id": tenant["tenant_id"], "run_id": run2.run_id})
    assert process_one_job(app.state.service, app.state.session_factory) is True
    job2 = api_client.get(f"/v1/model/jobs/{run2.run_id}", headers=headers)
    assert job2.json()["status"] == "completed"


def test_strict_multi_tenant_isolation(api_client: TestClient) -> None:
    t_a = _provision_tenant(api_client, "tenant_a", "Kopi A")
    t_b = _provision_tenant(api_client, "tenant_b", "Sushi B")
    h_a = {"X-API-Key": t_a["api_key"]}
    h_b = {"X-API-Key": t_b["api_key"]}

    api_client.post(
        "/v1/items/upsert",
        headers=h_a,
        json={"items": [{"item_id": "A1", "name": "Kopi A", "categories": ["coffee"], "price": 22000}]},
    )
    api_client.post(
        "/v1/items/upsert",
        headers=h_b,
        json={"items": [{"item_id": "B1", "name": "Salmon Roll", "categories": ["sushi"], "price": 55000}]},
    )

    tr_a = api_client.post("/v1/model/train", headers=h_a)
    assert tr_a.status_code == 200
    run_a = tr_a.json()["run_id"]

    # Tenant B cannot inspect Tenant A's training job
    assert api_client.get(f"/v1/model/jobs/{run_a}", headers=h_b).status_code == 404

    # Tenant B recommendations contain ONLY Tenant B items
    rec_a = api_client.post("/v1/recommend", headers=h_a, json={"top_n": 5}).json()
    rec_b = api_client.post("/v1/recommend", headers=h_b, json={"top_n": 5}).json()
    assert [r["item_id"] for r in rec_a["recommendations"]] == ["A1"]
    assert [r["item_id"] for r in rec_b["recommendations"]] == ["B1"]

    # Tenant B cannot submit feedback on Tenant A's recommendation_id
    fb_cross = api_client.post(
        "/v1/feedback",
        headers=h_b,
        json={
            "recommendation_id": rec_a["recommendation_id"],
            "item_id": "A1",
            "action": "click",
        },
    )
    assert fb_cross.status_code == 404


def test_closed_feedback_loop_and_stale_auto_retrain(api_client: TestClient) -> None:
    tenant = _provision_tenant(api_client, "loop_cafe", "Loop Cafe")
    headers = {"X-API-Key": tenant["api_key"]}

    api_client.post(
        "/v1/items/upsert",
        headers=headers,
        json={
            "items": [
                {"item_id": "L1", "name": "Latte", "categories": ["coffee"], "price": 25000},
                {"item_id": "L2", "name": "Donut", "categories": ["pastry"], "price": 15000},
                {"item_id": "L3", "name": "Tea", "categories": ["non_coffee"], "price": 18000},
            ]
        },
    )
    api_client.post("/v1/model/train", headers=headers)

    rec = api_client.post(
        "/v1/recommend",
        headers=headers,
        json={"cart_item_ids": ["L1"], "top_n": 2},
    ).json()

    # Order feedback syncs accepted add-on + cart item L1 into interactions for future training.
    fb = api_client.post(
        "/v1/feedback",
        headers=headers,
        json={
            "recommendation_id": rec["recommendation_id"],
            "item_id": "L2",
            "action": "order",
            "sync_to_interactions": True,
        },
    )
    assert fb.status_code == 200
    assert fb.json()["synced_interactions"] == 2

    app = api_client.app
    retrained_first = retrain_stale_tenants(app.state.service, app.state.session_factory)
    assert "loop_cafe" in retrained_first

    # Running again immediately finds no stale tenants.
    retrained_second = retrain_stale_tenants(app.state.service, app.state.session_factory)
    assert retrained_second == []


def test_cors_allowed_origins_configuration(tmp_path: Path) -> None:
    settings = Settings(
        database_url=f"sqlite:///{(tmp_path / 'cors.db').as_posix()}",
        redis_url=None,
        artifact_dir=tmp_path / "artifacts",
        admin_secret=ADMIN_SECRET,
        allowed_origins=("https://pos.trusted.id",),
    )
    with TestClient(create_app(settings)) as client:
        ok = client.get("/health", headers={"Origin": "https://pos.trusted.id"})
        assert ok.headers.get("access-control-allow-origin") == "https://pos.trusted.id"

        blocked = client.get("/health", headers={"Origin": "https://untrusted.example"})
        assert blocked.headers.get("access-control-allow-origin") is None

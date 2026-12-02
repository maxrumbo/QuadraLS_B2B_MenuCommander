"""FastAPI application factory for the B2B POS Menu Recommendation API."""

from __future__ import annotations

import logging
import uuid
from contextlib import asynccontextmanager
from datetime import datetime, timezone
from pathlib import Path
from typing import List, Optional

from fastapi import BackgroundTasks, Depends, FastAPI, HTTPException, Query, Request, Response, status
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import HTMLResponse
from sqlalchemy import select, text
from sqlalchemy.orm import Session

from api.config import PROJECT_ROOT, Settings, get_settings
from api.db.models import ApiKey, Item, ModelRun, Tenant
from api.db.session import create_db_engine, create_session_factory, init_db_schema
from api.observability import MetricsRegistry, StructuredLoggingMiddleware
from api.schemas import (
    AnalyticsSummaryResponse,
    ApiKeyCreateRequest,
    ApiKeyCreateResponse,
    BatchAckResponse,
    CatalogItemIn,
    FeedbackRequest,
    FeedbackResponse,
    HealthResponse,
    InteractionsBatchRequest,
    ItemsUpsertRequest,
    ModelRunResponse,
    RecommendRequest,
    RecommendResponse,
    TenantCreateRequest,
    TenantCreateResponse,
    UsersUpsertRequest,
)
from api.security import (
    generate_api_key,
    get_db_session,
    require_admin,
    require_tenant,
)
from api.services.cache import build_cache_backend
from api.services.recommender_service import RecommenderService

SANDBOX_HTML_PATH = PROJECT_ROOT / "web" / "index.html"
SANDBOX_LOGO_PATH = PROJECT_ROOT / "assets" / "brand" / "logo.svg"


def create_app(settings: Optional[Settings] = None) -> FastAPI:
    """Build and wire the FastAPI application instance."""
    cfg = settings or get_settings()
    logging.basicConfig(level=getattr(logging, cfg.log_level.upper(), logging.INFO))

    db_engine = create_db_engine(cfg.database_url)
    session_factory = create_session_factory(db_engine)
    cache = build_cache_backend(cfg.redis_url)
    metrics = MetricsRegistry()
    service = RecommenderService(
        artifact_dir=cfg.artifact_dir,
        cache=cache,
        metrics=metrics,
        cache_ttl_seconds=cfg.cache_ttl_seconds,
    )

    @asynccontextmanager
    async def lifespan(_app: FastAPI):
        init_db_schema(db_engine)
        yield
        db_engine.dispose()

    app = FastAPI(
        title="QuadraLS — B2B POS Menu Recommendation API",
        description=(
            "Multi-tenant Regularized Least Squares recommendation API for POS cashiers, "
            "QR menus, and F&B apps (member personalization, walk-in cart cross-sell, cold-start)."
        ),
        version="1.0.0",
        lifespan=lifespan,
    )
    app.state.settings = cfg
    app.state.db_engine = db_engine
    app.state.session_factory = session_factory
    app.state.cache = cache
    app.state.metrics = metrics
    app.state.service = service

    app.add_middleware(StructuredLoggingMiddleware)
    app.add_middleware(
        CORSMiddleware,
        allow_origins=list(cfg.allowed_origins),
        allow_credentials=False,
        allow_methods=["*"],
        allow_headers=["*"],
    )

    def _run_background_train(tenant_id: str, run_id: str) -> None:
        db = session_factory()
        try:
            service.execute_train_run(db, tenant_id=tenant_id, run_id=run_id)
        finally:
            db.close()

    # --- System & Sandbox Endpoints ---

    @app.get("/health", response_model=HealthResponse, tags=["System"])
    def health_check(db: Session = Depends(get_db_session)) -> HealthResponse:
        db.execute(text("SELECT 1"))
        return HealthResponse(
            status="ok",
            database=db_engine.dialect.name,
            cache_backend=cache.backend_name,
            loaded_tenants=service.loaded_tenant_count,
        )

    @app.get("/metrics", tags=["System"])
    def get_metrics() -> dict:
        return metrics.snapshot(loaded_tenants=service.loaded_tenant_count)

    @app.get("/sandbox", response_class=HTMLResponse, tags=["Sandbox"])
    def serve_sandbox() -> HTMLResponse:
        if not SANDBOX_HTML_PATH.exists():
            raise HTTPException(status_code=404, detail="Sandbox UI not found.")
        return HTMLResponse(content=SANDBOX_HTML_PATH.read_text(encoding="utf-8"))

    @app.get("/logo.svg", tags=["Sandbox"])
    def serve_logo() -> Response:
        if not SANDBOX_LOGO_PATH.exists():
            raise HTTPException(status_code=404, detail="Logo not found.")
        return Response(
            content=SANDBOX_LOGO_PATH.read_text(encoding="utf-8"),
            media_type="image/svg+xml",
        )

    # --- Admin Tenant & Key Provisioning ---

    @app.post(
        "/v1/admin/tenants",
        response_model=TenantCreateResponse,
        status_code=status.HTTP_201_CREATED,
        tags=["Admin"],
        dependencies=[Depends(require_admin)],
    )
    def create_tenant(
        payload: TenantCreateRequest,
        db: Session = Depends(get_db_session),
    ) -> TenantCreateResponse:
        if db.get(Tenant, payload.tenant_id) is not None:
            raise HTTPException(
                status_code=status.HTTP_409_CONFLICT,
                detail=f"Tenant {payload.tenant_id!r} already exists.",
            )

        tenant = Tenant(
            tenant_id=payload.tenant_id,
            name=payload.name,
            plan=payload.plan,
            rate_limit_per_min=payload.rate_limit_per_min,
            is_active=True,
        )
        raw_key, key_prefix, key_hash = generate_api_key()
        key_id = f"key_{uuid.uuid4().hex[:12]}"
        api_key = ApiKey(
            key_id=key_id,
            tenant_id=tenant.tenant_id,
            key_prefix=key_prefix,
            key_hash=key_hash,
            label="initial",
        )
        db.add(tenant)
        db.flush()
        db.add(api_key)
        db.commit()

        return TenantCreateResponse(
            tenant_id=tenant.tenant_id,
            name=tenant.name,
            plan=tenant.plan,
            key_id=key_id,
            key_prefix=key_prefix,
            api_key=raw_key,
        )

    @app.post(
        "/v1/admin/tenants/{tenant_id}/keys",
        response_model=ApiKeyCreateResponse,
        status_code=status.HTTP_201_CREATED,
        tags=["Admin"],
        dependencies=[Depends(require_admin)],
    )
    def issue_api_key(
        tenant_id: str,
        payload: ApiKeyCreateRequest,
        db: Session = Depends(get_db_session),
    ) -> ApiKeyCreateResponse:
        if db.get(Tenant, tenant_id) is None:
            raise HTTPException(status_code=404, detail="Tenant not found.")
        raw_key, key_prefix, key_hash = generate_api_key()
        key_id = f"key_{uuid.uuid4().hex[:12]}"
        db.add(
            ApiKey(
                key_id=key_id,
                tenant_id=tenant_id,
                key_prefix=key_prefix,
                key_hash=key_hash,
                label=payload.label,
            )
        )
        db.commit()
        return ApiKeyCreateResponse(
            key_id=key_id,
            tenant_id=tenant_id,
            key_prefix=key_prefix,
            api_key=raw_key,
            label=payload.label,
        )

    @app.delete(
        "/v1/admin/keys/{key_id}",
        status_code=status.HTTP_204_NO_CONTENT,
        tags=["Admin"],
        dependencies=[Depends(require_admin)],
    )
    def revoke_api_key(key_id: str, db: Session = Depends(get_db_session)) -> Response:
        key_row = db.get(ApiKey, key_id)
        if key_row is None:
            raise HTTPException(status_code=404, detail="API key not found.")
        key_row.revoked_at = datetime.now(timezone.utc)
        db.commit()
        return Response(status_code=status.HTTP_204_NO_CONTENT)

    # --- Tenant Data Ingestion Endpoints ---

    @app.post("/v1/items/upsert", response_model=BatchAckResponse, tags=["Catalog"])
    def upsert_items(
        payload: ItemsUpsertRequest,
        tenant: Tenant = Depends(require_tenant),
        db: Session = Depends(get_db_session),
    ) -> BatchAckResponse:
        count = service.upsert_items(db, tenant.tenant_id, payload.items)
        return BatchAckResponse(tenant_id=tenant.tenant_id, processed=count)

    @app.get("/v1/items", response_model=List[CatalogItemIn], tags=["Catalog"])
    def list_items(
        tenant: Tenant = Depends(require_tenant),
        db: Session = Depends(get_db_session),
    ) -> List[CatalogItemIn]:
        rows = db.scalars(
            select(Item).where(Item.tenant_id == tenant.tenant_id).order_by(Item.item_id)
        ).all()
        return [
            CatalogItemIn(
                item_id=r.item_id,
                name=r.name,
                categories=list(r.categories or []),
                tags=list(r.tags or []),
                price=r.price,
                price_tier=r.price_tier,
                available=r.available,
                latitude=r.latitude,
                longitude=r.longitude,
                attributes=dict(r.attributes or {}),
            )
            for r in rows
        ]

    @app.post("/v1/users/upsert", response_model=BatchAckResponse, tags=["Users"])
    def upsert_users(
        payload: UsersUpsertRequest,
        tenant: Tenant = Depends(require_tenant),
        db: Session = Depends(get_db_session),
    ) -> BatchAckResponse:
        count = service.upsert_users(db, tenant.tenant_id, payload.users)
        return BatchAckResponse(tenant_id=tenant.tenant_id, processed=count)

    @app.post("/v1/interactions", response_model=BatchAckResponse, tags=["Interactions"])
    def post_interactions(
        payload: InteractionsBatchRequest,
        tenant: Tenant = Depends(require_tenant),
        db: Session = Depends(get_db_session),
    ) -> BatchAckResponse:
        count = service.record_interactions(db, tenant.tenant_id, payload.interactions)
        return BatchAckResponse(tenant_id=tenant.tenant_id, processed=count)

    # --- Model Training Endpoints ---

    @app.post("/v1/model/train", response_model=ModelRunResponse, tags=["Training"])
    def train_model(
        response: Response,
        background_tasks: BackgroundTasks,
        async_mode: bool = Query(default=False, description="Queue training asynchronously (HTTP 202)."),
        tenant: Tenant = Depends(require_tenant),
        db: Session = Depends(get_db_session),
    ) -> ModelRunResponse:
        run = service.create_train_run(db, tenant.tenant_id)
        if async_mode:
            response.status_code = status.HTTP_202_ACCEPTED
            if cache.backend_name == "redis":
                cache.enqueue_train_job({"tenant_id": tenant.tenant_id, "run_id": run.run_id})
            else:
                background_tasks.add_task(_run_background_train, tenant.tenant_id, run.run_id)
            return ModelRunResponse(
                run_id=run.run_id,
                tenant_id=run.tenant_id,
                status=run.status,
                metrics=run.metrics or {},
                error_message=run.error_message,
                created_at=run.created_at,
                completed_at=run.completed_at,
            )

        completed = service.execute_train_run(db, tenant.tenant_id, run.run_id)
        if completed.status == "failed":
            raise HTTPException(
                status_code=status.HTTP_400_BAD_REQUEST,
                detail=completed.error_message or "Training failed.",
            )
        return ModelRunResponse(
            run_id=completed.run_id,
            tenant_id=completed.tenant_id,
            status=completed.status,
            metrics=completed.metrics or {},
            error_message=completed.error_message,
            created_at=completed.created_at,
            completed_at=completed.completed_at,
        )

    @app.get("/v1/model/jobs/{run_id}", response_model=ModelRunResponse, tags=["Training"])
    def get_train_job(
        run_id: str,
        tenant: Tenant = Depends(require_tenant),
        db: Session = Depends(get_db_session),
    ) -> ModelRunResponse:
        run = db.get(ModelRun, run_id)
        if run is None or run.tenant_id != tenant.tenant_id:
            raise HTTPException(status_code=404, detail="Training job not found.")
        return ModelRunResponse(
            run_id=run.run_id,
            tenant_id=run.tenant_id,
            status=run.status,
            metrics=run.metrics or {},
            error_message=run.error_message,
            created_at=run.created_at,
            completed_at=run.completed_at,
        )

    # --- Recommendation, Feedback, & Analytics Endpoints ---

    @app.post("/v1/recommend", response_model=RecommendResponse, tags=["Recommendations"])
    def recommend(
        payload: RecommendRequest,
        tenant: Tenant = Depends(require_tenant),
        db: Session = Depends(get_db_session),
    ) -> RecommendResponse:
        return service.recommend(db, tenant.tenant_id, payload)

    @app.post("/v1/feedback", response_model=FeedbackResponse, tags=["Feedback"])
    def submit_feedback(
        payload: FeedbackRequest,
        tenant: Tenant = Depends(require_tenant),
        db: Session = Depends(get_db_session),
    ) -> FeedbackResponse:
        try:
            event, synced = service.record_feedback(db, tenant.tenant_id, payload)
        except ValueError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc
        return FeedbackResponse(
            status="recorded",
            recommendation_id=event.recommendation_id,
            item_id=event.item_id,
            action=event.action,
            synced_interactions=synced,
        )

    @app.get("/v1/analytics/summary", response_model=AnalyticsSummaryResponse, tags=["Analytics"])
    def analytics_summary(
        tenant: Tenant = Depends(require_tenant),
        db: Session = Depends(get_db_session),
    ) -> AnalyticsSummaryResponse:
        return service.get_analytics_summary(db, tenant.tenant_id)

    return app


app = create_app()

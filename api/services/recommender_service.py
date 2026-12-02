"""Tenant-scoped training, artifact management, inference, and analytics service."""

from __future__ import annotations

import hashlib
import json
import threading
import time
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Dict, List, Optional, Tuple

from sqlalchemy import desc, select
from sqlalchemy.orm import Session

from api.db.models import FeedbackEvent, Interaction, Item, ModelRun, RecommendationLog, User
from api.observability import MetricsRegistry
from api.schemas import (
    AnalyticsSummaryResponse,
    CatalogItemIn,
    FeedbackRequest,
    InteractionIn,
    RecommendRequest,
    RecommendedItemOut,
    RecommendResponse,
    UserProfileIn,
)
from api.services.cache import InMemoryCacheBackend, RedisCacheBackend
from quadrals.artifacts import load_model_bundle, save_model_bundle
from quadrals.pos_engine import POSMenuRecommender
from quadrals.schemas import CatalogItem, InteractionRecord, UserEntity


def _utcnow() -> datetime:
    return datetime.now(timezone.utc)


def _orm_item_to_schema(row: Item) -> CatalogItem:
    return CatalogItem(
        item_id=row.item_id,
        name=row.name,
        categories=frozenset(c.lower() for c in (row.categories or [])),
        tags=frozenset(t.lower() for t in (row.tags or [])),
        price=row.price,
        price_tier=row.price_tier,
        available=bool(row.available),
        latitude=row.latitude,
        longitude=row.longitude,
        attributes=dict(row.attributes or {}),
    )


def _orm_user_to_schema(row: User) -> UserEntity:
    return UserEntity(
        user_id=row.user_id,
        budget_tier=row.budget_tier,
        max_price=row.max_price,
        preferred_categories=frozenset(c.lower() for c in (row.preferred_categories or [])),
        preferred_tags=frozenset(t.lower() for t in (row.preferred_tags or [])),
        latitude=row.latitude,
        longitude=row.longitude,
        attributes=dict(row.attributes or {}),
    )


class RecommenderService:
    """Coordinates PostgreSQL state, isolated model artifacts, cache, and inference."""

    def __init__(
        self,
        artifact_dir: Path,
        cache: InMemoryCacheBackend | RedisCacheBackend,
        metrics: MetricsRegistry,
        cache_ttl_seconds: int = 60,
    ) -> None:
        self.artifact_dir = Path(artifact_dir)
        self.artifact_dir.mkdir(parents=True, exist_ok=True)
        self.cache = cache
        self.metrics = metrics
        self.cache_ttl_seconds = cache_ttl_seconds

        self._lock = threading.Lock()
        self._loaded_models: Dict[str, Tuple[str, POSMenuRecommender]] = {}

    @property
    def loaded_tenant_count(self) -> int:
        with self._lock:
            return len(self._loaded_models)

    def upsert_items(self, db: Session, tenant_id: str, items: List[CatalogItemIn]) -> int:
        """Insert or update menu items scoped to tenant_id."""
        existing_rows = {
            row.item_id: row
            for row in db.scalars(select(Item).where(Item.tenant_id == tenant_id)).all()
        }
        now = _utcnow()
        for item in items:
            cats = sorted({c.strip().lower() for c in item.categories if c.strip()})
            tags = sorted({t.strip().lower() for t in item.tags if t.strip()})
            row = existing_rows.get(item.item_id)
            if row is None:
                row = Item(
                    tenant_id=tenant_id,
                    item_id=item.item_id,
                    name=item.name,
                    categories=cats,
                    tags=tags,
                    price=item.price,
                    price_tier=item.price_tier,
                    available=item.available,
                    latitude=item.latitude,
                    longitude=item.longitude,
                    attributes=dict(item.attributes),
                    updated_at=now,
                )
                db.add(row)
                existing_rows[item.item_id] = row
            else:
                row.name = item.name
                row.categories = cats
                row.tags = tags
                row.price = item.price
                row.price_tier = item.price_tier
                row.available = item.available
                row.latitude = item.latitude
                row.longitude = item.longitude
                row.attributes = dict(item.attributes)
                row.updated_at = now

        db.commit()
        self.cache.delete_prefix(f"rec:{tenant_id}:")
        return len(items)

    def upsert_users(self, db: Session, tenant_id: str, users: List[UserProfileIn]) -> int:
        """Insert or update customer profiles scoped to tenant_id."""
        existing_rows = {
            row.user_id: row
            for row in db.scalars(select(User).where(User.tenant_id == tenant_id)).all()
        }
        now = _utcnow()
        for user in users:
            cats = sorted({c.strip().lower() for c in user.preferred_categories if c.strip()})
            tags = sorted({t.strip().lower() for t in user.preferred_tags if t.strip()})
            row = existing_rows.get(user.user_id)
            if row is None:
                row = User(
                    tenant_id=tenant_id,
                    user_id=user.user_id,
                    budget_tier=user.budget_tier,
                    max_price=user.max_price,
                    preferred_categories=cats,
                    preferred_tags=tags,
                    latitude=user.latitude,
                    longitude=user.longitude,
                    attributes=dict(user.attributes),
                    updated_at=now,
                )
                db.add(row)
                existing_rows[user.user_id] = row
            else:
                row.budget_tier = user.budget_tier
                row.max_price = user.max_price
                row.preferred_categories = cats
                row.preferred_tags = tags
                row.latitude = user.latitude
                row.longitude = user.longitude
                row.attributes = dict(user.attributes)
                row.updated_at = now

        db.commit()
        self.cache.delete_prefix(f"rec:{tenant_id}:")
        return len(users)

    def record_interactions(
        self, db: Session, tenant_id: str, interactions: List[InteractionIn]
    ) -> int:
        """Append POS transaction or user interaction events for tenant_id."""
        now = _utcnow()
        for event in interactions:
            db.add(
                Interaction(
                    tenant_id=tenant_id,
                    user_id=event.user_id,
                    item_id=event.item_id,
                    order_id=event.order_id,
                    event_type=event.event_type,
                    value=event.value,
                    meal_slot=event.meal_slot,
                    created_at=now,
                )
            )
        db.commit()
        return len(interactions)

    def create_train_run(self, db: Session, tenant_id: str) -> ModelRun:
        """Create a queued ModelRun record."""
        run = ModelRun(
            run_id=f"run_{uuid.uuid4().hex[:12]}",
            tenant_id=tenant_id,
            status="queued",
            metrics={},
            created_at=_utcnow(),
        )
        db.add(run)
        db.commit()
        db.refresh(run)
        return run

    def execute_train_run(self, db: Session, tenant_id: str, run_id: str) -> ModelRun:
        """Train tenant-isolated POSMenuRecommender, save artifact, and hot-swap memory cache."""
        run = db.get(ModelRun, run_id)
        if run is None or run.tenant_id != tenant_id:
            raise ValueError(f"ModelRun {run_id!r} not found for tenant {tenant_id!r}.")

        run.status = "running"
        db.commit()

        try:
            db_items = db.scalars(select(Item).where(Item.tenant_id == tenant_id)).all()
            if not db_items:
                raise ValueError("Cannot train model: tenant has no items in catalog.")

            db_users = db.scalars(select(User).where(User.tenant_id == tenant_id)).all()
            db_interactions = db.scalars(
                select(Interaction).where(Interaction.tenant_id == tenant_id)
            ).all()

            items = [_orm_item_to_schema(r) for r in db_items]
            users = [_orm_user_to_schema(r) for r in db_users]
            interactions = [
                InteractionRecord(
                    user_id=r.user_id,
                    item_id=r.item_id,
                    event_type=r.event_type,
                    value=r.value,
                    order_id=r.order_id,
                    meal_slot=r.meal_slot,
                )
                for r in db_interactions
            ]

            engine = POSMenuRecommender().fit(items, users, interactions)
            out_dir = self.artifact_dir / tenant_id / run_id
            metrics = {
                "n_items": len(items),
                "n_users": len(engine.user_ids_),
                "n_interactions": len(interactions),
                "n_observed_pairs": int(engine.observed_mask_.sum()),
                "global_mean": round(float(engine.global_mean_), 4),
            }
            save_model_bundle(engine, out_dir, metadata={"tenant_id": tenant_id, "run_id": run_id, **metrics})

            run.status = "completed"
            run.artifact_path = str(out_dir)
            run.metrics = metrics
            run.completed_at = _utcnow()
            db.commit()
            db.refresh(run)

            with self._lock:
                self._loaded_models[tenant_id] = (run_id, engine)
            self.cache.delete_prefix(f"rec:{tenant_id}:")
            return run
        except Exception as exc:
            run.status = "failed"
            run.error_message = str(exc)
            run.completed_at = _utcnow()
            db.commit()
            db.refresh(run)
            return run

    def _get_or_load_engine(
        self, db: Session, tenant_id: str
    ) -> Tuple[Optional[str], Optional[POSMenuRecommender]]:
        latest_run = db.scalars(
            select(ModelRun)
            .where(ModelRun.tenant_id == tenant_id, ModelRun.status == "completed")
            .order_by(desc(ModelRun.completed_at))
            .limit(1)
        ).first()

        if latest_run is None or not latest_run.artifact_path:
            return None, None

        with self._lock:
            cached = self._loaded_models.get(tenant_id)
            if cached is not None and cached[0] == latest_run.run_id:
                return cached

        bundle_path = Path(latest_run.artifact_path)
        if not bundle_path.exists():
            return None, None

        engine = load_model_bundle(bundle_path)
        with self._lock:
            self._loaded_models[tenant_id] = (latest_run.run_id, engine)
        return latest_run.run_id, engine

    def _build_cold_start_fallback_engine(
        self, db: Session, tenant_id: str
    ) -> Optional[POSMenuRecommender]:
        """Serve contextual recommendations immediately even before first /model/train."""
        db_items = db.scalars(select(Item).where(Item.tenant_id == tenant_id)).all()
        if not db_items:
            return None
        items = [_orm_item_to_schema(r) for r in db_items]
        return POSMenuRecommender().fit(items, users=[], interactions=[])

    def _sync_live_availability(
        self, db: Session, tenant_id: str, engine: POSMenuRecommender
    ) -> List[str]:
        """Return item_ids currently marked unavailable in DB so sold-out menu items are filtered."""
        rows = db.scalars(
            select(Item.item_id).where(Item.tenant_id == tenant_id, Item.available.is_(False))
        ).all()
        return list(rows)

    def recommend(
        self, db: Session, tenant_id: str, payload: RecommendRequest
    ) -> RecommendResponse:
        """Generate or fetch cached Top-N recommendations and log served recommendation."""
        start = time.perf_counter()
        run_id, engine = self._get_or_load_engine(db, tenant_id)
        fallback_used = False

        if engine is None:
            engine = self._build_cold_start_fallback_engine(db, tenant_id)
            fallback_used = True
            if engine is None:
                rec_id = f"rec_{uuid.uuid4().hex[:12]}"
                return RecommendResponse(
                    recommendation_id=rec_id,
                    tenant_id=tenant_id,
                    model_mode="empty_catalog",
                    model_run_id=None,
                    latency_ms=round((time.perf_counter() - start) * 1000.0, 2),
                    cached=False,
                    recommendations=[],
                )

        # Cache lookup keyed by tenant + run_id + request parameters.
        req_hash = hashlib.sha256(
            json.dumps(payload.model_dump(mode="json"), sort_keys=True).encode("utf-8")
        ).hexdigest()[:16]
        cache_key = f"rec:{tenant_id}:{run_id or 'fallback'}:{req_hash}"
        cached_payload = self.cache.get_json(cache_key)

        if cached_payload is not None:
            self.metrics.record_cache(hit=True)
            latency_ms = round((time.perf_counter() - start) * 1000.0, 2)
            rec_id = f"rec_{uuid.uuid4().hex[:12]}"
            recs_out = [RecommendedItemOut(**item) for item in cached_payload["recommendations"]]
            mode = cached_payload["model_mode"]
            self._log_recommendation(
                db, rec_id, tenant_id, payload, [r.item_id for r in recs_out], mode, run_id, latency_ms
            )
            return RecommendResponse(
                recommendation_id=rec_id,
                tenant_id=tenant_id,
                model_mode=mode,
                model_run_id=run_id,
                latency_ms=latency_ms,
                cached=True,
                recommendations=recs_out,
            )

        self.metrics.record_cache(hit=False)

        guest_entity: Optional[UserEntity] = None
        if payload.guest_profile is not None:
            gp = payload.guest_profile
            guest_entity = UserEntity(
                user_id=payload.user_id or "guest",
                budget_tier=gp.budget_tier,
                max_price=gp.max_price,
                preferred_categories=frozenset(c.lower() for c in gp.preferred_categories),
                preferred_tags=frozenset(t.lower() for t in gp.preferred_tags),
                latitude=gp.latitude,
                longitude=gp.longitude,
            )

        unavailable_ids = self._sync_live_availability(db, tenant_id, engine)
        merged_excludes = list(set(payload.exclude_item_ids) | set(unavailable_ids))

        results, mode = engine.recommend(
            user_id=payload.user_id,
            guest_profile=guest_entity,
            cart_item_ids=payload.cart_item_ids,
            meal_slot=payload.meal_slot,
            top_n=payload.top_n,
            price_max=payload.price_max,
            required_categories=payload.required_categories,
            exclude_item_ids=merged_excludes,
            max_distance_km=payload.max_distance_km,
            exclude_interacted=payload.exclude_interacted,
        )
        if fallback_used:
            mode = "cold_start_fallback"

        recs_out = [
            RecommendedItemOut(
                rank=r.rank,
                item_id=r.item_id,
                name=r.name,
                categories=r.categories,
                tags=r.tags,
                price=r.price,
                predicted_rating=r.predicted_rating,
                rank_score=r.rank_score,
                distance_km=r.distance_km,
                reasons=r.reasons,
            )
            for r in results
        ]

        self.cache.set_json(
            cache_key,
            {
                "model_mode": mode,
                "recommendations": [r.model_dump() for r in recs_out],
            },
            ttl_seconds=self.cache_ttl_seconds,
        )

        latency_ms = round((time.perf_counter() - start) * 1000.0, 2)
        rec_id = f"rec_{uuid.uuid4().hex[:12]}"
        self._log_recommendation(
            db, rec_id, tenant_id, payload, [r.item_id for r in recs_out], mode, run_id, latency_ms
        )

        return RecommendResponse(
            recommendation_id=rec_id,
            tenant_id=tenant_id,
            model_mode=mode,
            model_run_id=run_id,
            latency_ms=latency_ms,
            cached=False,
            recommendations=recs_out,
        )

    def _log_recommendation(
        self,
        db: Session,
        recommendation_id: str,
        tenant_id: str,
        payload: RecommendRequest,
        served_ids: List[str],
        model_mode: str,
        run_id: Optional[str],
        latency_ms: float,
    ) -> None:
        db.add(
            RecommendationLog(
                recommendation_id=recommendation_id,
                tenant_id=tenant_id,
                user_id=payload.user_id,
                cart_item_ids=list(payload.cart_item_ids),
                served_item_ids=served_ids,
                model_mode=model_mode,
                run_id=run_id,
                latency_ms=latency_ms,
                created_at=_utcnow(),
            )
        )
        db.commit()

    def record_feedback(
        self, db: Session, tenant_id: str, payload: FeedbackRequest
    ) -> Tuple[FeedbackEvent, int]:
        """Record conversion feedback and optionally sync positive actions into interactions."""
        rec_log = db.get(RecommendationLog, payload.recommendation_id)
        if rec_log is None or rec_log.tenant_id != tenant_id:
            raise ValueError("recommendation_id not found for this tenant.")

        now = _utcnow()
        event = FeedbackEvent(
            tenant_id=tenant_id,
            recommendation_id=payload.recommendation_id,
            item_id=payload.item_id,
            action=payload.action,
            created_at=now,
        )
        db.add(event)

        synced = 0
        if payload.sync_to_interactions and payload.action in {"click", "add_to_cart", "order"}:
            eff_user = payload.user_id or rec_log.user_id or f"walkin_{rec_log.recommendation_id}"
            order_ref = rec_log.recommendation_id if payload.action in {"add_to_cart", "order"} else None
            db.add(
                Interaction(
                    tenant_id=tenant_id,
                    user_id=eff_user,
                    item_id=payload.item_id,
                    order_id=order_ref,
                    event_type=payload.action,
                    value=None,
                    meal_slot=None,
                    created_at=now,
                )
            )
            synced += 1

            # Also pair cart items under the same order_id when an add-on order is accepted.
            if payload.action == "order" and rec_log.cart_item_ids:
                for cart_item_id in rec_log.cart_item_ids:
                    if cart_item_id == payload.item_id:
                        continue
                    db.add(
                        Interaction(
                            tenant_id=tenant_id,
                            user_id=eff_user,
                            item_id=cart_item_id,
                            order_id=order_ref,
                            event_type="order",
                            value=None,
                            meal_slot=None,
                            created_at=now,
                        )
                    )
                    synced += 1

        db.commit()
        db.refresh(event)
        return event, synced

    def get_analytics_summary(self, db: Session, tenant_id: str) -> AnalyticsSummaryResponse:
        """Aggregate CTR, order conversion rate, and p95 latency per tenant."""
        logs = db.scalars(
            select(RecommendationLog).where(RecommendationLog.tenant_id == tenant_id)
        ).all()
        feedbacks = db.scalars(
            select(FeedbackEvent).where(FeedbackEvent.tenant_id == tenant_id)
        ).all()
        latest_run = db.scalars(
            select(ModelRun)
            .where(ModelRun.tenant_id == tenant_id, ModelRun.status == "completed")
            .order_by(desc(ModelRun.completed_at))
            .limit(1)
        ).first()

        impressions = sum(1 for f in feedbacks if f.action == "impression")
        clicks = sum(1 for f in feedbacks if f.action == "click")
        add_to_carts = sum(1 for f in feedbacks if f.action == "add_to_cart")
        orders = sum(1 for f in feedbacks if f.action == "order")

        denom = impressions if impressions > 0 else len(logs)
        ctr = (clicks / denom) if denom > 0 else 0.0
        conv = (orders / denom) if denom > 0 else 0.0

        latencies = sorted(l.latency_ms for l in logs)
        p95 = latencies[min(len(latencies) - 1, int(len(latencies) * 0.95))] if latencies else 0.0

        return AnalyticsSummaryResponse(
            tenant_id=tenant_id,
            total_recommendations=len(logs),
            impressions=impressions,
            clicks=clicks,
            add_to_carts=add_to_carts,
            orders=orders,
            ctr=round(ctr, 4),
            conversion_rate=round(conv, 4),
            p95_latency_ms=round(p95, 2),
            active_run_id=latest_run.run_id if latest_run else None,
        )

"""Standalone asynchronous training worker with optional periodic auto-retrain."""

from __future__ import annotations

import logging
import signal
import sys
import time
from pathlib import Path
from typing import List

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from sqlalchemy import desc, func, select

from api.config import get_settings
from api.db.models import Interaction, Item, ModelRun, Tenant
from api.db.session import create_db_engine, create_session_factory, init_db_schema
from api.observability import MetricsRegistry
from api.services.cache import build_cache_backend
from api.services.recommender_service import RecommenderService

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
logger = logging.getLogger("pos_recommender.worker")


def process_one_job(service: RecommenderService, session_factory) -> bool:
    """Dequeue and execute one queued training job; return True if a job was processed."""
    job = service.cache.pop_train_job(timeout_seconds=2)
    if job is None:
        return False

    tenant_id = job["tenant_id"]
    run_id = job["run_id"]
    logger.info("Starting training job run_id=%s tenant_id=%s", run_id, tenant_id)
    db = session_factory()
    try:
        run = service.execute_train_run(db, tenant_id=tenant_id, run_id=run_id)
        logger.info("Finished training job run_id=%s status=%s", run_id, run.status)
    finally:
        db.close()
    return True


def retrain_stale_tenants(service: RecommenderService, session_factory) -> List[str]:
    """Retrain active tenants that received new interactions since their latest completed run."""
    retrained: List[str] = []
    db = session_factory()
    try:
        active_tenants = db.scalars(select(Tenant).where(Tenant.is_active.is_(True))).all()
        for tenant in active_tenants:
            tid = tenant.tenant_id
            has_items = db.scalar(select(func.count(Item.id)).where(Item.tenant_id == tid)) or 0
            if has_items == 0:
                continue

            latest_interaction_ts = db.scalar(
                select(func.max(Interaction.created_at)).where(Interaction.tenant_id == tid)
            )
            if latest_interaction_ts is None:
                continue

            latest_run = db.scalars(
                select(ModelRun)
                .where(ModelRun.tenant_id == tid, ModelRun.status == "completed")
                .order_by(desc(ModelRun.completed_at))
                .limit(1)
            ).first()

            needs_retrain = (
                latest_run is None
                or latest_run.completed_at is None
                or latest_interaction_ts > latest_run.completed_at
            )
            if needs_retrain:
                run = service.create_train_run(db, tid)
                done = service.execute_train_run(db, tid, run.run_id)
                if done.status == "completed":
                    retrained.append(tid)
                    logger.info("Auto-retrained stale tenant=%s run_id=%s", tid, done.run_id)
    finally:
        db.close()
    return retrained


def run_worker() -> None:
    """Continuously poll Redis/queue for async jobs and optionally run periodic auto-retrain."""
    settings = get_settings()
    engine = create_db_engine(settings.database_url)
    init_db_schema(engine)
    session_factory = create_session_factory(engine)
    cache = build_cache_backend(settings.redis_url)
    service = RecommenderService(
        artifact_dir=settings.artifact_dir,
        cache=cache,
        metrics=MetricsRegistry(),
        cache_ttl_seconds=settings.cache_ttl_seconds,
    )

    running = True

    def _stop(_sig, _frame):
        nonlocal running
        running = False

    signal.signal(signal.SIGINT, _stop)
    signal.signal(signal.SIGTERM, _stop)

    interval_sec = max(0, settings.auto_retrain_interval_minutes) * 60
    next_retrain_at = time.monotonic() + interval_sec if interval_sec > 0 else float("inf")

    logger.info(
        "POS training worker started (queue backend=%s, auto_retrain_min=%d)",
        cache.backend_name,
        settings.auto_retrain_interval_minutes,
    )
    while running:
        processed = process_one_job(service, session_factory)
        if interval_sec > 0 and time.monotonic() >= next_retrain_at:
            retrain_stale_tenants(service, session_factory)
            next_retrain_at = time.monotonic() + interval_sec
        if not processed and cache.backend_name == "memory":
            time.sleep(0.5)
    logger.info("POS training worker stopped cleanly.")


if __name__ == "__main__":
    run_worker()

"""Standalone asynchronous training worker consuming queued tenant train jobs."""

from __future__ import annotations

import logging
import signal
import sys
import time
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from api.config import get_settings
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


def run_worker() -> None:
    """Continuously poll Redis/queue for async model training jobs."""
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

    logger.info("POS training worker started (queue backend=%s)", cache.backend_name)
    while running:
        processed = process_one_job(service, session_factory)
        if not processed and cache.backend_name == "memory":
            time.sleep(0.5)
    logger.info("POS training worker stopped cleanly.")


if __name__ == "__main__":
    run_worker()

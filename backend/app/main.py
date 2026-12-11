"""FastAPI application factory.

``create_app()`` builds a fresh app from explicit settings. Tests can therefore
create apps with different configuration (e.g. an unreachable database), and
importing this module has no side effects such as opening DB connections.
"""

import asyncio
import logging
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager

from fastapi import FastAPI

from app.adapters.llm import RateLimitPacer
from app.adapters.storage import LocalFileStorage
from app.adapters.vector_store import PgVectorStore
from app.agent.graph import BoundedInMemorySaver
from app.agent.metrics import AgentMetrics
from app.api.v1.router import api_router
from app.core.config import Settings, get_settings
from app.core.errors import register_exception_handlers
from app.core.logging import configure_logging
from app.core.rate_limit import InMemoryRateLimiter
from app.db.session import create_engine, create_session_factory
from app.middleware.body_limit import BodySizeLimitMiddleware
from app.middleware.origin_check import OriginCheckMiddleware
from app.middleware.request_id import RequestIdMiddleware
from app.workers.tasks import CeleryJobDispatcher

logger = logging.getLogger(__name__)


def create_app(settings: Settings | None = None) -> FastAPI:
    settings = settings or get_settings()
    configure_logging(settings.log_level, settings.log_format)

    @asynccontextmanager
    async def lifespan(app: FastAPI) -> AsyncIterator[None]:
        # The engine connects lazily, so startup succeeds even if Postgres is down;
        # /ready reports that state instead of the process crash-looping.
        engine = create_engine(settings)
        app.state.engine = engine
        app.state.session_factory = create_session_factory(engine)
        logger.info("Application startup", extra={"environment": settings.environment})
        try:
            yield
        finally:
            await engine.dispose()
            logger.info("Application shutdown")

    app = FastAPI(
        title=settings.app_name,
        version="0.1.0",
        lifespan=lifespan,
        docs_url="/api/docs",
        redoc_url=None,
        openapi_url="/api/openapi.json",
    )
    app.state.settings = settings
    app.state.rate_limiter = InMemoryRateLimiter(max_keys=settings.rate_limit_max_keys)
    app.state.storage = LocalFileStorage(settings.upload_dir)
    app.state.dispatcher = CeleryJobDispatcher(settings.redis_url)
    app.state.vector_store = PgVectorStore()
    app.state.query_embed_semaphore = asyncio.Semaphore(settings.query_embedding_max_concurrency)
    app.state.llm_pacer = RateLimitPacer(
        rpm_limit=settings.llm_rpm_limit,
        tpm_limit=settings.llm_tpm_limit,
    )
    app.state.llm_provider = None
    app.state.agent_checkpointer = BoundedInMemorySaver()
    app.state.agent_metrics = AgentMetrics()

    register_exception_handlers(app)
    # Middleware order: last added is outermost.
    # RequestId -> OriginCheck -> BodySizeLimit -> FastAPI router
    app.add_middleware(
        BodySizeLimitMiddleware,
        max_body_bytes=settings.max_upload_bytes + settings.multipart_overhead_bytes,
    )
    app.add_middleware(OriginCheckMiddleware, allowed_origins=settings.allowed_origins)
    app.add_middleware(RequestIdMiddleware)
    app.include_router(api_router)
    return app

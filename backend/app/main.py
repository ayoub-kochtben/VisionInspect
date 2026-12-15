"""Point d'entrée FastAPI."""

from __future__ import annotations

import threading
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

from app.api.routes_inspections import VERSION, router
from app.config import Settings, get_settings
from app.logging_utils import configure_logging, get_logger
from app.services.inspection_service import InspectionService

logger = get_logger("main")


def create_app(
    settings: Settings | None = None,
    service: InspectionService | None = None,
    warmup: bool = True,
) -> FastAPI:
    configure_logging()
    settings = settings or get_settings()

    @asynccontextmanager
    async def lifespan(app: FastAPI) -> AsyncIterator[None]:
        inspection_service = service or InspectionService(settings)
        interrupted = inspection_service.repository.fail_unfinished(
            "Inspection interrompue par un redémarrage du serveur."
        )
        if interrupted:
            logger.warning("inspections_interrupted", extra={"data": {"count": interrupted}})
        app.state.inspection_service = inspection_service
        if warmup:  # charge modèles et index en arrière-plan sans bloquer le démarrage
            threading.Thread(target=lambda: inspection_service.components, daemon=True).start()
        yield

    app = FastAPI(
        title="VisionInspect AI",
        version=VERSION,
        description="Inspection automatique de chaussées par 5 agents orchestrés par LangGraph.",
        lifespan=lifespan,
    )
    app.add_middleware(
        CORSMiddleware,
        allow_origins=settings.cors_origin_list,
        allow_methods=["GET", "POST"],
        allow_headers=["*"],
    )
    app.include_router(router)
    return app


app = create_app()

"""FastAPI application entry point for Blackjack Lab."""

import os

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

from app.api.model_lab import router as model_lab_router
from app.api.next_move_ai import router as next_move_ai_router
from app.api.rooms import router as rooms_router
from app.api.routes import router as api_router


def parse_cors_origins() -> list[str]:
    """Parse allowed CORS origins from CORS_ORIGINS or FRONTEND_URL environment variables."""
    raw = os.getenv("CORS_ORIGINS", "").strip()
    if raw:
        origins = [origin.strip().rstrip("/") for origin in raw.split(",") if origin.strip()]
        if origins:
            return origins

    frontend_url = os.getenv("FRONTEND_URL", "").strip().rstrip("/")
    if frontend_url:
        return [frontend_url]

    return ["*"]


def create_app() -> FastAPI:
    """Construct and configure the FastAPI application."""
    application = FastAPI(
        title="Blackjack Lab API",
        version="2.0.0",
        description="Game state engine, capability-token isolation, and Monte Carlo probability research API.",
    )
    application.add_middleware(
        CORSMiddleware,
        allow_origins=parse_cors_origins(),
        allow_credentials=False,
        allow_methods=["*"],
        allow_headers=["*"],
    )

    @application.get("/", include_in_schema=False)
    def root_status() -> dict[str, str]:
        return {
            "status": "ok",
            "service": "blackjack-lab-api",
            "health": "/api/health",
        }

    application.include_router(api_router)
    application.include_router(rooms_router)
    application.include_router(model_lab_router)
    application.include_router(next_move_ai_router)
    return application


app = create_app()


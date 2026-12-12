"""FastAPI application entry point for Blackjack Lab."""

from fastapi import FastAPI

from app.api.routes import router as api_router


def create_app() -> FastAPI:
    """Construct and configure the FastAPI application."""
    application = FastAPI(
        title="Blackjack Lab API",
        version="2.0.0",
        description="Game state engine, capability-token isolation, and Monte Carlo probability research API.",
    )
    application.include_router(api_router)
    return application


app = create_app()

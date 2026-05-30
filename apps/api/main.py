from __future__ import annotations

from fastapi import FastAPI

from apps.api.routes.experiments import router as experiments_router


def create_app() -> FastAPI:
    app = FastAPI(
        title="NeuroFL Ops API",
        description="Read-only control plane for federated MLOps experiment artifacts.",
        version="0.1.0",
    )

    @app.get("/health", tags=["health"])
    def health() -> dict[str, str]:
        return {
            "status": "ok",
            "service": "neuroflops-api",
        }

    app.include_router(experiments_router)

    return app


app = create_app()


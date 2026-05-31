from __future__ import annotations

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

from apps.api.routes.experiments import router as experiments_router


def create_app() -> FastAPI:
    app = FastAPI(
        title="NeuroFL Ops API",
        description="Read-only control plane for federated MLOps experiment artifacts.",
        version="0.1.0",
    )

    app.add_middleware(
        CORSMiddleware,
        allow_origins=[
            "http://localhost:5173",
            "http://127.0.0.1:5173",
        ],
        allow_credentials=True,
        allow_methods=["*"],
        allow_headers=["*"],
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


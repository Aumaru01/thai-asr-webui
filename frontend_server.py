"""Static server for the frontend, on its own port (server.frontend in config.yaml).

/config.js tells the page where the backend is, so ports live only in config.yaml."""
from __future__ import annotations

import json
from pathlib import Path

from fastapi import FastAPI
from fastapi.responses import Response
from fastapi.staticfiles import StaticFiles

from backend.config import AppConfig, load_config

FRONTEND_DIR = Path(__file__).resolve().parent / "frontend"


def create_frontend_app(cfg: AppConfig | None = None) -> FastAPI:
    cfg = cfg or load_config()
    app = FastAPI(title="ASR Frontend", docs_url=None, redoc_url=None, openapi_url=None)

    @app.get("/config.js")
    def config_js():
        data = {"backendUrl": cfg.server.public_backend_url, "backendPort": cfg.server.backend.port}
        return Response(f"window.ASR_CONFIG = {json.dumps(data)};\n", media_type="application/javascript",
                        headers={"Cache-Control": "no-store"})

    # Make the browser revalidate every file, so an update is never mixed with a stale cached app.js.
    @app.middleware("http")
    async def no_cache(request, call_next):
        response = await call_next(request)
        response.headers.setdefault("Cache-Control", "no-cache")
        return response

    app.mount("/", StaticFiles(directory=FRONTEND_DIR, html=True), name="static")
    return app


if __name__ == "__main__":
    import uvicorn
    c = load_config()
    uvicorn.run(create_frontend_app(c), host=c.server.frontend.host, port=c.server.frontend.port)

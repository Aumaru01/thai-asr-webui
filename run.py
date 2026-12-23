"""Start backend and frontend together, on the ports in config.yaml.

    python run.py                    # both
    python run.py --only backend     # just the API
    python run.py --only frontend    # just the static page
    ASR_CONFIG=other.yaml python run.py
"""
from __future__ import annotations

import argparse
import asyncio
import socket
import sys

import uvicorn

from backend.config import ConfigError, load_config


def port_free(host: str, port: int) -> bool:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        try:
            s.bind(("0.0.0.0" if host in ("0.0.0.0", "::") else host, port))
            return True
        except OSError:
            return False


async def main(only: str | None) -> None:
    try:
        cfg = load_config()
    except ConfigError as e:
        sys.exit(f"[config] {e}")

    servers = []
    if only in (None, "backend"):
        from backend.main import create_app
        servers.append(("backend", cfg.server.backend, create_app(cfg)))
    if only in (None, "frontend"):
        from frontend_server import create_frontend_app
        servers.append(("frontend", cfg.server.frontend, create_frontend_app(cfg)))

    for name, hp, _ in servers:
        if not port_free(hp.host, hp.port):
            sys.exit(f"[config] port {hp.port} ({name}) ถูกใช้งานอยู่: เปลี่ยน server.{name}.port ใน {cfg.path.name}")

    for name, hp, _ in servers:
        shown = "localhost" if hp.host in ("0.0.0.0", "127.0.0.1", "::") else hp.host
        print(f"  {name:9s} http://{shown}:{hp.port}")
    await asyncio.gather(*(uvicorn.Server(uvicorn.Config(app, host=hp.host, port=hp.port, log_level="info",
                                                         ws_max_size=4 * 1024 * 1024)).serve()
                           for _, hp, app in servers))


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--only", choices=["backend", "frontend"])
    asyncio.run(main(p.parse_args().only))

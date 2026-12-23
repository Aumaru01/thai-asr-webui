"""Start backend and frontend together, on the ports in config.yaml.

    python run.py                    # both
    python run.py --only backend     # just the API
    python run.py --only frontend    # just the static page
    ASR_CONFIG=other.yaml python run.py
"""
from __future__ import annotations

import argparse
import asyncio
import glob
import os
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


def drop_foreign_cudnn() -> None:
    """Re-exec without LD_LIBRARY_PATH entries that hold a cuDNN outside this Python env.

    torch ships its own cuDNN and loads its sub-libraries lazily. A system cuDNN of another
    version on LD_LIBRARY_PATH (e.g. exported in ~/.bashrc) gets mixed in, and the first conv
    fails with CUDNN_STATUS_SUBLIBRARY_LOADING_FAILED. The loader reads LD_LIBRARY_PATH only at
    process start, so changing os.environ is not enough: we must exec again.
    """
    if not sys.platform.startswith("linux") or os.environ.get("ASR_LD_CLEANED"):
        return
    paths = [p for p in os.environ.get("LD_LIBRARY_PATH", "").split(os.pathsep) if p]
    prefix = os.path.realpath(sys.prefix) + os.sep

    def foreign(p: str) -> bool:
        real = os.path.realpath(p)
        return not real.startswith(prefix) and bool(glob.glob(os.path.join(real, "libcudnn*.so*")))

    dropped = [p for p in paths if foreign(p)]
    if not dropped:
        return
    kept = [p for p in paths if p not in dropped]
    print(f"[run] ignoring cuDNN outside this env on LD_LIBRARY_PATH: {sorted(set(dropped))}", flush=True)
    os.environ["LD_LIBRARY_PATH"] = os.pathsep.join(kept)
    os.environ["ASR_LD_CLEANED"] = "1"
    os.execv(sys.executable, [sys.executable] + sys.argv)


if __name__ == "__main__":
    drop_foreign_cudnn()
    p = argparse.ArgumentParser()
    p.add_argument("--only", choices=["backend", "frontend"])
    asyncio.run(main(p.parse_args().only))

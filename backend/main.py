"""FastAPI backend for the ASR web app.

    GET  /api/health          model status (loading / ready / error) and its capabilities
    POST /api/transcribe      multipart "file" (WAV/FLAC/OGG) -> {text, syllables, duration, ...}
    WS   /api/stream          live: send float32 little-endian PCM at the model's sample rate,
                              then the text message {"type": "end"}; receives partial / final JSON
    POST /api/model/check     {"model_id", "backend"?} -> checks a model (no download, no code run)
    POST /api/model/reload    re-reads config.yaml and loads its model (keeps the old one on failure)
    GET  /api/models          the model menu: choices, devices, what is loaded
    POST /api/model/load      {"model_id", "device", "save"} -> validate, then switch model / device
"""
from __future__ import annotations

import json
import logging
import time
from contextlib import asynccontextmanager
from dataclasses import replace
from typing import Optional

import numpy as np
from fastapi import FastAPI, File, HTTPException, Request, UploadFile, WebSocket, WebSocketDisconnect
from fastapi.concurrency import run_in_threadpool
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel

from . import audio
from .config import BACKENDS, DEVICES, AppConfig, ConfigError, load_config, save_model_selection
from .model_loader import ModelManager, ModelValidationError, available_devices, check_model, is_downloaded

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
log = logging.getLogger("asr.api")


class CheckRequest(BaseModel):
    model_id: str
    backend: Optional[str] = None
    revision: Optional[str] = None


class LoadRequest(BaseModel):
    model_id: str
    device: str = "auto"
    save: bool = False


def cors_settings(cfg: AppConfig) -> dict:
    fp = cfg.server.frontend.port
    origins = {f"http://localhost:{fp}", f"http://127.0.0.1:{fp}", *cfg.server.cors_origins}
    host = cfg.server.frontend.host
    regex = None
    if host in ("0.0.0.0", "::"):
        regex = rf"https?://[^/]+:{fp}"      # served on every interface: allow any host on the frontend port
    else:
        origins.add(f"http://{host}:{fp}")
    return {"allow_origins": sorted(origins), "allow_origin_regex": regex}


def create_app(cfg: Optional[AppConfig] = None) -> FastAPI:
    cfg = cfg or load_config()
    manager = ModelManager()

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        manager.load_async(cfg.model)          # server answers /api/health while the model loads
        yield

    app = FastAPI(title="ASR API", lifespan=lifespan)
    app.state.cfg, app.state.manager = cfg, manager
    app.add_middleware(CORSMiddleware, allow_methods=["*"], allow_headers=["*"], **cors_settings(cfg))

    def ready_engine():
        eng = manager.engine
        if eng is None:
            if manager.status == "loading":
                raise HTTPException(503, f"โมเดลกำลังโหลด ({manager.step})")
            msg = manager.error["message"] if manager.error else "ยังไม่ได้โหลดโมเดล"
            raise HTTPException(503, f"โมเดลใช้งานไม่ได้: {msg}")
        return eng

    @app.get("/api/health")
    def health():
        return {**manager.describe(), "config": {"model_id": app.state.cfg.model.id,
                                                  "max_upload_mb": app.state.cfg.limits.max_upload_mb,
                                                  "max_audio_seconds": app.state.cfg.limits.max_audio_seconds,
                                                  "allow_reload": app.state.cfg.server.allow_reload,
                                                  "allow_model_switch": app.state.cfg.server.allow_model_switch}}

    @app.post("/api/transcribe")
    async def transcribe(file: UploadFile = File(...)):
        eng = ready_engine()
        limits = app.state.cfg.limits
        data = await file.read(int(limits.max_upload_mb * 1024 * 1024) + 1)
        if len(data) > limits.max_upload_mb * 1024 * 1024:
            raise HTTPException(413, f"ไฟล์ใหญ่เกิน {limits.max_upload_mb:g} MB")
        try:
            wav, sr = audio.decode(data)
        except audio.AudioError as e:
            raise HTTPException(400, str(e))
        duration = len(wav) / sr
        if duration > limits.max_audio_seconds:
            raise HTTPException(413, f"เสียงยาว {duration:.0f} วินาที เกินกำหนด {limits.max_audio_seconds:g} วินาที")

        def run():
            x = audio.resample(wav, sr, eng.sample_rate)
            texts, syllables = [], []
            t0 = time.perf_counter()
            limit = app.state.manager.config.max_chunk_seconds if app.state.manager.config else 30
            if eng.max_chunk_seconds:
                limit = min(limit, eng.max_chunk_seconds)
            for start, piece in audio.split(x, eng.sample_rate, limit):
                with manager.lock:
                    r = eng.transcribe(piece)
                off = start / eng.sample_rate
                texts.append(r["text"])
                syllables += [{**s, "start": round(s["start"] + off, 2), "end": round(s["end"] + off, 2)}
                              for s in r.get("syllables", [])]
            return texts, syllables, time.perf_counter() - t0

        try:
            texts, syllables, elapsed = await run_in_threadpool(run)
        except Exception as e:
            log.exception("transcription failed")
            raise HTTPException(500, f"ถอดเสียงไม่สำเร็จ: {type(e).__name__}: {e}")
        sep = "" if eng.backend == "infer_py" else " "
        return {"text": sep.join(t for t in texts if t).strip(), "syllables": syllables,
                "duration": round(duration, 2), "elapsed": round(elapsed, 3),
                "rtf": round(elapsed / duration, 3) if duration else None,
                "chunks": len(texts), "model": eng.model_id}

    @app.websocket("/api/stream")
    async def stream(ws: WebSocket):
        await ws.accept()
        eng = manager.engine
        if eng is None or not eng.supports_stream:
            await ws.send_json({"type": "error", "message": "โมเดลยังไม่พร้อม หรือไม่รองรับการพูดสด (ใช้โหมดอัดเสียงแทน)"})
            await ws.close()
            return
        await ws.send_json({"type": "ready", "sample_rate": eng.sample_rate, "model": eng.model_id})
        st = await run_in_threadpool(eng.new_stream)
        max_samples = int(app.state.cfg.limits.max_audio_seconds * eng.sample_rate)
        got, last_text = 0, None

        def feed(piece):
            with manager.lock:
                return st.feed(piece)

        def finish():
            with manager.lock:
                return st.finish()

        try:
            while True:
                msg = await ws.receive()
                if msg["type"] == "websocket.disconnect":
                    return
                if msg.get("bytes") is not None:
                    piece = np.frombuffer(msg["bytes"], dtype="<f4")
                    got += len(piece)
                    if got > max_samples:
                        await ws.send_json({"type": "error", "message": "เกินความยาวสูงสุดที่กำหนด หยุดการถอดเสียง"})
                        break
                    r = await run_in_threadpool(feed, piece)
                    if r["text"] != last_text:
                        last_text = r["text"]
                        await ws.send_json({"type": "partial", **r})
                elif msg.get("text"):
                    try:
                        cmd = json.loads(msg["text"])
                    except ValueError:
                        cmd = {}
                    if cmd.get("type") == "end":
                        break
            r = await run_in_threadpool(finish)
            await ws.send_json({"type": "final", **r, "duration": round(got / eng.sample_rate, 2)})
            await ws.close()
        except WebSocketDisconnect:
            pass
        except Exception as e:
            log.exception("stream failed")
            try:
                await ws.send_json({"type": "error", "message": f"{type(e).__name__}: {e}"})
                await ws.close()
            except Exception:
                pass

    @app.post("/api/model/check")
    async def model_check(req: CheckRequest):
        if req.backend and req.backend not in BACKENDS:
            raise HTTPException(400, f"backend ต้องเป็นหนึ่งใน {BACKENDS}")
        mc = replace(app.state.cfg.model, id=req.model_id.strip(),
                     backend=req.backend or "auto", revision=req.revision)
        try:
            return await run_in_threadpool(check_model, mc)
        except ModelValidationError as e:
            return {"ok": False, "model_id": mc.id, "stage": e.stage, "message": str(e)}

    @app.get("/api/models")
    async def models():
        mc = app.state.cfg.model
        ids = list(dict.fromkeys([mc.id, *mc.choices]))
        loaded = manager.engine.model_id if manager.engine else None
        if loaded and loaded not in ids:
            ids.append(loaded)
        devices = await run_in_threadpool(available_devices)
        return {"choices": [{"id": i, "downloaded": is_downloaded(i), "default": i == mc.id} for i in ids],
                "devices": devices, "current": manager.engine.describe() if manager.engine else None,
                "requested_device": manager.config.device if manager.config else mc.device,
                "default_device": mc.device, "allow_switch": app.state.cfg.server.allow_model_switch}

    @app.post("/api/model/load")
    async def model_load(req: LoadRequest):
        if not app.state.cfg.server.allow_model_switch:
            raise HTTPException(403, "ปิดการเปลี่ยนโมเดลจากหน้าเว็บไว้ใน config (server.allow_model_switch)")
        if manager.status == "loading":
            raise HTTPException(409, "กำลังโหลดโมเดลอยู่ รอให้เสร็จก่อน")
        if req.device not in DEVICES:
            raise HTTPException(400, f"device ต้องเป็นหนึ่งใน {DEVICES}")
        base = app.state.cfg.model
        model_id = req.model_id.strip()
        same = model_id == base.id                     # keep backend / revision only for the configured model
        mc = replace(base, id=model_id, device=req.device,
                     backend=base.backend if same else "auto", revision=base.revision if same else None)
        try:
            info = await run_in_threadpool(check_model, mc)   # metadata + trust: nothing downloaded or run yet
        except ModelValidationError as e:
            return {"ok": False, "model_id": model_id, "stage": e.stage, "message": str(e)}
        if req.device == "cuda" and not any(d["id"] == "cuda" for d in await run_in_threadpool(available_devices)):
            return {"ok": False, "model_id": model_id, "stage": "device", "message": "เครื่องนี้ไม่มี GPU ที่ใช้ได้"}
        saved = False
        if req.save:
            try:
                save_model_selection(app.state.cfg.path, model_id, req.device)
                app.state.cfg.model = replace(base, id=model_id, device=req.device)
                saved = True
            except ConfigError as e:
                return {"ok": False, "model_id": model_id, "stage": "save", "message": str(e)}
        manager.load_async(mc)
        return {"ok": True, "message": f"กำลังโหลด {model_id} ({info['backend']}, {req.device})", "saved": saved,
                "downloaded": is_downloaded(model_id)}

    @app.post("/api/model/reload")
    async def model_reload(request: Request):
        if not app.state.cfg.server.allow_reload:
            raise HTTPException(403, "ปิดการ reload ไว้ใน config (server.allow_reload)")
        if manager.status == "loading":
            raise HTTPException(409, "กำลังโหลดโมเดลอยู่")
        try:
            new_cfg = load_config(app.state.cfg.path)
        except ConfigError as e:
            raise HTTPException(400, f"config ไม่ถูกต้อง: {e}")
        # quick check first so an invalid model is reported at once, without unloading the current one
        try:
            await run_in_threadpool(check_model, new_cfg.model)
        except ModelValidationError as e:
            return {"ok": False, "stage": e.stage, "message": str(e)}
        notes = []
        old = app.state.cfg.server
        if (new_cfg.server.backend, new_cfg.server.frontend) != (old.backend, old.frontend):
            notes.append("ค่า port/host เปลี่ยน: ต้องรีสตาร์ท server (python run.py) จึงจะมีผล")
        app.state.cfg = replace(new_cfg, server=old)    # server settings apply only on restart
        manager.load_async(new_cfg.model)
        return {"ok": True, "message": f"กำลังโหลด {new_cfg.model.id}", "notes": notes}

    return app


app = create_app()

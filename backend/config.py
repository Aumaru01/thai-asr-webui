"""Load and validate config.yaml."""
from __future__ import annotations

import json
import os
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Optional

import yaml

ROOT = Path(__file__).resolve().parent.parent
DEFAULT_CONFIG = ROOT / "config.yaml"


class ConfigError(Exception):
    pass


@dataclass
class ModelConfig:
    id: str
    revision: Optional[str] = None
    backend: str = "auto"
    device: str = "auto"
    hf_token: Optional[str] = None
    trust_remote_code: bool = False
    options: dict = field(default_factory=dict)
    smoke_test: bool = True
    max_chunk_seconds: float = 30.0
    choices: list = field(default_factory=list)   # models offered in the web UI's model menu
    # model.id and choices as written in config.yaml; fixed at load time so a runtime switch
    # (dataclasses.replace(..., id=other)) cannot make another model trusted
    trusted_ids: frozenset = frozenset()

    def trusted(self, model_id: str) -> bool:
        """May this model's own code (infer.py) run? Only for models config.yaml names."""
        return self.trust_remote_code and model_id in self.trusted_ids

    @property
    def token(self) -> Optional[str]:
        return self.hf_token or os.environ.get("HF_TOKEN") or None


@dataclass
class HostPort:
    host: str
    port: int


@dataclass
class ServerConfig:
    backend: HostPort
    frontend: HostPort
    public_backend_url: Optional[str] = None
    cors_origins: list = field(default_factory=list)
    allow_reload: bool = True
    allow_model_switch: bool = True


@dataclass
class Limits:
    max_upload_mb: float = 50
    max_audio_seconds: float = 600


@dataclass
class AppConfig:
    model: ModelConfig
    server: ServerConfig
    limits: Limits
    path: Path


BACKENDS = ("auto", "infer_py", "nemo_onnx", "ctranslate2", "transformers")
DEVICES = ("auto", "cpu", "cuda")


def _port(value: Any, name: str) -> int:
    try:
        p = int(value)
    except (TypeError, ValueError):
        raise ConfigError(f"{name} ต้องเป็นตัวเลข (ได้ {value!r})")
    if not 1 <= p <= 65535:
        raise ConfigError(f"{name} ต้องอยู่ระหว่าง 1-65535 (ได้ {p})")
    return p


def _hostport(raw: Any, name: str, default_port: int) -> HostPort:
    raw = raw or {}
    if not isinstance(raw, dict):
        raise ConfigError(f"{name} ต้องเป็น mapping ที่มี host และ port")
    return HostPort(host=str(raw.get("host") or "127.0.0.1"),
                    port=_port(raw.get("port", default_port), f"{name}.port"))


def config_path() -> Path:
    return Path(os.environ.get("ASR_CONFIG", DEFAULT_CONFIG)).resolve()


def load_config(path: Optional[Path] = None) -> AppConfig:
    path = Path(path) if path else config_path()
    if not path.exists():
        example = ROOT / "config.example.yaml"
        hint = f" — คัดลอกจากตัวอย่างก่อน: copy \"{example.name}\" \"{path.name}\"" if example.exists() else ""
        raise ConfigError(f"ไม่พบไฟล์ config: {path}{hint}")
    try:
        raw = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
    except yaml.YAMLError as e:
        raise ConfigError(f"อ่าน {path.name} ไม่ได้ (YAML ผิดรูปแบบ): {e}")

    m = raw.get("model") or {}
    if not isinstance(m, dict) or not str(m.get("id") or "").strip():
        raise ConfigError("ต้องระบุ model.id ใน config")
    backend = str(m.get("backend") or "auto")
    if backend not in BACKENDS:
        raise ConfigError(f"model.backend ต้องเป็นหนึ่งใน {BACKENDS} (ได้ {backend!r})")
    device = str(m.get("device") or "auto")
    if device not in DEVICES:
        raise ConfigError(f"model.device ต้องเป็นหนึ่งใน {DEVICES} (ได้ {device!r})")
    try:
        chunk = float(m.get("max_chunk_seconds", 30))
    except (TypeError, ValueError):
        raise ConfigError("model.max_chunk_seconds ต้องเป็นตัวเลข")
    if chunk < 5:
        raise ConfigError("model.max_chunk_seconds ต้องไม่น้อยกว่า 5")

    model = ModelConfig(
        id=str(m["id"]).strip(),
        revision=m.get("revision") or None,
        backend=backend,
        device=device,
        hf_token=m.get("hf_token") or None,
        trust_remote_code=bool(m.get("trust_remote_code", False)),
        options=dict(m.get("options") or {}),
        smoke_test=bool(m.get("smoke_test", True)),
        max_chunk_seconds=chunk,
        choices=[str(c).strip() for c in (m.get("choices") or []) if str(c).strip()],
    )
    model.trusted_ids = frozenset({model.id, *model.choices})

    s = raw.get("server") or {}
    server = ServerConfig(
        backend=_hostport(s.get("backend"), "server.backend", 8000),
        frontend=_hostport(s.get("frontend"), "server.frontend", 5500),
        public_backend_url=s.get("public_backend_url") or None,
        cors_origins=list(s.get("cors_origins") or []),
        allow_reload=bool(s.get("allow_reload", True)),
        allow_model_switch=bool(s.get("allow_model_switch", True)),
    )
    if server.backend.port == server.frontend.port:
        raise ConfigError("server.backend.port และ server.frontend.port ต้องไม่ซ้ำกัน")

    lim = raw.get("limits") or {}
    limits = Limits(max_upload_mb=float(lim.get("max_upload_mb", 50)),
                    max_audio_seconds=float(lim.get("max_audio_seconds", 600)))

    return AppConfig(model=model, server=server, limits=limits, path=path)


def _yaml_scalar(value: str) -> str:
    return value if re.fullmatch(r"[\w./:\-]+", value) and value not in ("null", "true", "false") else json.dumps(value)


def _write_raw(path: Path, text: str) -> None:
    with open(path, "w", encoding="utf-8", newline="") as f:
        f.write(text)


def save_model_selection(path: Path, model_id: str, device: str) -> None:
    """Set model.id and model.device in config.yaml in place, keeping its comments and layout."""
    with open(path, encoding="utf-8", newline="") as f:    # newline="": keep the file's own line endings
        original = f.read()
    lines = original.splitlines(keepends=True)
    values = {"id": model_id, "device": device}
    in_model, done = False, set()
    for i, line in enumerate(lines):
        if re.match(r"^\S", line):
            in_model = line.startswith("model:")
            continue
        m = re.match(r"^(  (id|device):[ \t]*)([^#\r\n]*?)([ \t]*#[^\r\n]*)?(\r?\n)?$", line) if in_model else None
        if m and m.group(2) not in done:
            lines[i] = f"{m.group(1)}{_yaml_scalar(values[m.group(2)])}{m.group(4) or ''}{m.group(5) or ''}"
            done.add(m.group(2))
    missing = set(values) - done
    if missing:
        raise ConfigError(f"ไม่พบ model.{', model.'.join(sorted(missing))} ใน {path.name} จึงบันทึกไม่ได้")
    _write_raw(path, "".join(lines))
    try:
        cfg = load_config(path)
        assert cfg.model.id == model_id and cfg.model.device == device
    except Exception as e:                      # never leave a broken config behind
        _write_raw(path, original)
        raise ConfigError(f"บันทึก {path.name} ไม่สำเร็จ: {e}")

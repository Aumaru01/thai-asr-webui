"""Validate, download and load an ASR model.

Four backends are supported:

* ``infer_py``     - a repo that ships its own ``infer.py`` exposing ``Model.load(dir, ...)`` and
                     ``Model.transcribe(samples) -> {"text", "syllables"}`` (e.g. paxalabs/paxa-poopeyasr-50m).
                     Optional ``Model.stream()`` with ``feed()`` / ``finish()`` enables live streaming.
* ``nemo_onnx``    - a NeMo RNN-T exported to ONNX: encoder*.onnx + decoder_joint*.onnx + tokens.txt
                     (e.g. geniustree/pruksa), run with onnxruntime only.
* ``ctranslate2``  - a Whisper model converted to CTranslate2: model.bin + vocabulary.* + config.json
                     (``ct2-transformers-converter`` output), run with faster-whisper.
* ``transformers`` - any transformers CTC / speech-seq2seq model (Whisper, Wav2Vec2, HuBERT, ...).

Validation runs in stages, each failing with a ModelValidationError that says what is wrong:
  1. the model exists (local folder or Hugging Face repo) and we have access to it
  2. its task / files fit a supported backend
  3. it downloads and loads
  4. (optional) a smoke test: transcribing 1 s of quiet noise returns text
"""
from __future__ import annotations

import importlib.util
import json
import logging
import os
import re
import sys
import threading
import uuid
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Optional

import numpy as np

from . import nemo_onnx
from .config import ROOT, ModelConfig

log = logging.getLogger("asr.model")

ASR_TASK = "automatic-speech-recognition"
INFER_PY_WEIGHTS = {"fp32": "model.safetensors", "bf16": "model.bf16.safetensors", "int8": "model.int8.safetensors"}
MODELS_DIR = Path(os.environ.get("ASR_MODELS_DIR", ROOT / "models"))
REPO_ID_RE = re.compile(r"^([A-Za-z0-9][\w.\-]*/)?[A-Za-z0-9][\w.\-]*$")   # owner/name (or legacy name)


class ModelValidationError(Exception):
    """The configured model cannot be used. ``stage`` says which check failed."""

    def __init__(self, message: str, stage: str = "validate"):
        super().__init__(message)
        self.stage = stage


# --------------------------------------------------------------------------------------------
# Stage 1-2: inspect without downloading weights or running any model code
# --------------------------------------------------------------------------------------------
@dataclass
class ModelInfo:
    model_id: str
    source: str                       # "local" | "hub"
    files: list[str]
    pipeline_tag: Optional[str] = None
    model_type: Optional[str] = None
    architectures: list[str] = field(default_factory=list)
    gated: Any = False
    local_dir: Optional[str] = None


def _read_local_config(folder: Path) -> dict:
    cfg = folder / "config.json"
    if not cfg.is_file():
        return {}
    try:
        return json.loads(cfg.read_text(encoding="utf-8"))
    except Exception:
        return {}


def _info_from_folder(model_id: str, folder: Path, source: str) -> ModelInfo:
    files = sorted(str(p.relative_to(folder)).replace("\\", "/") for p in folder.rglob("*") if p.is_file())
    cfg = _read_local_config(folder)
    return ModelInfo(model_id=model_id, source=source, files=files,
                     model_type=cfg.get("model_type"), architectures=list(cfg.get("architectures") or []),
                     local_dir=str(folder))


def inspect_model(mc: ModelConfig) -> ModelInfo:
    """Stage 1: does the model exist and can we reach it?"""
    model_id = mc.id
    local = Path(os.path.expanduser(model_id))
    if local.is_dir():
        return _info_from_folder(model_id, local.resolve(), "local")
    looks_like_path = model_id.startswith((".", "/", "~")) or "\\" in model_id or re.match(r"^[A-Za-z]:", model_id)
    if looks_like_path:
        raise ModelValidationError(f"ไม่พบโฟลเดอร์โมเดล '{model_id}' ในเครื่อง", "exists")
    if not REPO_ID_RE.match(model_id):
        raise ModelValidationError(
            f"'{model_id}' ไม่ใช่ Hugging Face repo id ที่ถูกต้อง (ต้องเป็นรูปแบบ owner/name) และไม่ใช่โฟลเดอร์ในเครื่อง",
            "exists")

    from huggingface_hub import HfApi, hf_hub_download
    from huggingface_hub.utils import (GatedRepoError, HfHubHTTPError, RepositoryNotFoundError,
                                       RevisionNotFoundError)
    try:
        info = HfApi().model_info(model_id, revision=mc.revision, token=mc.token)
    except GatedRepoError:
        raise ModelValidationError(
            f"'{model_id}' เป็นโมเดล gated: เข้า https://huggingface.co/{model_id} กดยอมรับเงื่อนไข "
            "แล้วตั้ง model.hf_token / env HF_TOKEN หรือรัน `huggingface-cli login`", "access")
    except RepositoryNotFoundError:
        raise ModelValidationError(
            f"ไม่พบโมเดล '{model_id}' บน Hugging Face (ชื่อผิด หรือเป็น private repo ที่ token ไม่มีสิทธิ์)", "exists")
    except RevisionNotFoundError:
        raise ModelValidationError(f"ไม่พบ revision '{mc.revision}' ของ '{model_id}'", "exists")
    except (HfHubHTTPError, OSError) as e:
        # Offline or hub down: use the copy downloaded earlier, if any.
        folder = local_model_dir(model_id)
        if not (folder / "config.json").is_file():
            raise ModelValidationError(f"ติดต่อ Hugging Face ไม่ได้และยังไม่เคยดาวน์โหลดโมเดลนี้: {e}", "exists")
        log.warning("Hub unreachable (%s); using downloaded copy at %s", e, folder)
        return _info_from_folder(model_id, folder, "downloaded")

    cfg = info.config or {}
    files = [s.rfilename for s in (info.siblings or [])]
    if not cfg.get("model_type") and not cfg.get("architectures") and "config.json" in files:
        # The hub metadata has no config (gated repos, custom models): read config.json itself.
        # This only downloads one small JSON file and runs no code. It also proves we have file access.
        try:
            path = hf_hub_download(model_id, "config.json", revision=mc.revision, token=mc.token,
                                   local_dir=local_model_dir(model_id))
            cfg = json.loads(Path(path).read_text(encoding="utf-8"))
        except GatedRepoError:
            raise ModelValidationError(
                f"'{model_id}' เป็นโมเดล gated และ token นี้ยังไม่มีสิทธิ์: เข้า https://huggingface.co/{model_id} "
                "กดยอมรับเงื่อนไข แล้วตั้ง model.hf_token / env HF_TOKEN หรือรัน `huggingface-cli login`", "access")
        except Exception as e:
            log.warning("could not read config.json of %s: %s", model_id, e)
    return ModelInfo(model_id=model_id, source="hub", files=files,
                     pipeline_tag=info.pipeline_tag, model_type=cfg.get("model_type"),
                     architectures=list(cfg.get("architectures") or []), gated=getattr(info, "gated", False))


def local_model_dir(model_id: str) -> Path:
    """Where a hub model is downloaded: real files under ./models (the HF cache uses symlinks,
    which Windows refuses without admin rights or Developer Mode)."""
    return MODELS_DIR / model_id.replace("/", "__")


def _transformers_asr_types() -> set[str]:
    try:
        from transformers.models.auto.modeling_auto import (MODEL_FOR_CTC_MAPPING_NAMES,
                                                            MODEL_FOR_SPEECH_SEQ_2_SEQ_MAPPING_NAMES)
    except Exception:
        return set()
    return set(MODEL_FOR_CTC_MAPPING_NAMES) | set(MODEL_FOR_SPEECH_SEQ_2_SEQ_MAPPING_NAMES)


def _fit_infer_py(info: ModelInfo, mc: ModelConfig) -> Optional[str]:
    """None if the model fits the infer_py backend, else why not."""
    files = set(info.files)
    missing = [f for f in ("infer.py", "config.json") if f not in files]
    if missing:
        return f"ไม่มีไฟล์ {', '.join(missing)}"
    weights = str(mc.options.get("weights", "fp32"))
    if weights not in INFER_PY_WEIGHTS:
        return f"model.options.weights ต้องเป็นหนึ่งใน {list(INFER_PY_WEIGHTS)} (ได้ {weights!r})"
    if INFER_PY_WEIGHTS[weights] not in files:
        return f"ไม่มีไฟล์ weights '{INFER_PY_WEIGHTS[weights]}' สำหรับ weights={weights}"
    return None


def _fit_transformers(info: ModelInfo) -> Optional[str]:
    asr_types = _transformers_asr_types()
    if not asr_types:
        return "ยังไม่ได้ติดตั้ง transformers"
    if "config.json" not in set(info.files):
        return "ไม่มี config.json แบบ transformers"
    if info.model_type and info.model_type in asr_types:
        return None
    if any(a.endswith(("ForCTC", "ForSpeechSeq2Seq")) or a == "WhisperForConditionalGeneration"
           for a in info.architectures):
        return None
    if info.model_type or info.architectures:
        return (f"model_type '{info.model_type}' / architectures {info.architectures} "
                "ไม่ใช่สถาปัตยกรรม ASR ที่ transformers รองรับ")
    return "config.json ไม่มี model_type (ไม่ใช่โมเดลรูปแบบ transformers)"


def _fit_nemo_onnx(info: ModelInfo, mc: ModelConfig) -> Optional[str]:
    try:
        import onnxruntime  # noqa: F401
    except ImportError:
        return "ยังไม่ได้ติดตั้ง onnxruntime (pip install onnxruntime)"
    _, why = nemo_onnx.find_files(info.files, mc.options.get("onnx_variant"))
    return why


def _fit_ctranslate2(info: ModelInfo, mc: ModelConfig) -> Optional[str]:
    files = set(info.files)
    if "model.bin" not in files:
        return "ไม่มีไฟล์ model.bin"
    if not files & {"vocabulary.json", "vocabulary.txt"}:
        return "ไม่มีไฟล์ vocabulary.json / vocabulary.txt ของ CTranslate2"
    # A CTranslate2 Whisper config.json carries the language token ids; other CT2 models
    # (translation, LLMs) do not. For hub repos inspect_model already fetched config.json.
    folder = Path(info.local_dir) if info.local_dir else local_model_dir(info.model_id)
    cfg = _read_local_config(folder)
    if "lang_ids" not in cfg and "alignment_heads" not in cfg:
        return "config.json ไม่ใช่โมเดล Whisper แบบ CTranslate2 (ไม่มี lang_ids)"
    if importlib.util.find_spec("faster_whisper") is None:
        return "ยังไม่ได้ติดตั้ง faster-whisper (pip install faster-whisper)"
    return None


FITS = {"infer_py": _fit_infer_py, "nemo_onnx": _fit_nemo_onnx, "ctranslate2": _fit_ctranslate2,
        "transformers": lambda info, mc: _fit_transformers(info)}


def choose_backend(info: ModelInfo, mc: ModelConfig) -> str:
    """Stage 2: which backend can run this model?"""
    if info.pipeline_tag and info.pipeline_tag != ASR_TASK:
        raise ModelValidationError(
            f"'{info.model_id}' เป็นโมเดลประเภท '{info.pipeline_tag}' ไม่ใช่ '{ASR_TASK}' (speech-to-text)", "task")

    reasons = {}
    candidates = list(FITS) if mc.backend == "auto" else [mc.backend]
    for b in candidates:
        why = FITS[b](info, mc)
        if why is None:
            return b
        reasons[b] = why
    detail = "; ".join(f"{b}: {r}" for b, r in reasons.items())
    raise ModelValidationError(f"'{info.model_id}' ใช้กับ backend ที่รองรับไม่ได้ ({detail})", "backend")


def _untrusted_msg(mc: ModelConfig) -> str:
    if not mc.trust_remote_code:
        return "โมเดลนี้ต้องรัน infer.py จาก repo: ตั้ง model.trust_remote_code: true ใน config ถ้าเชื่อถือ repo นี้"
    return (f"'{mc.id}' ต้องรัน infer.py จาก repo จึงใช้ได้เฉพาะเมื่อมีชื่ออยู่ใน model.id หรือ model.choices "
            "ของ config.yaml (เพิ่มชื่อเองถ้าเชื่อถือ repo นี้)")


def is_downloaded(model_id: str) -> bool:
    folder = Path(os.path.expanduser(model_id))
    if folder.is_dir():
        return True
    d = local_model_dir(model_id)
    return d.is_dir() and any(p.suffix in (".onnx", ".safetensors", ".bin") for p in d.rglob("*"))


def available_devices() -> list[dict]:
    """Devices this machine can run models on, for the UI's device menu."""
    devices = [{"id": "auto", "label": "auto"}, {"id": "cpu", "label": "CPU"}]
    gpu = None
    try:
        import torch
        if torch.cuda.is_available():
            gpu = torch.cuda.get_device_name(0)
    except Exception:
        pass
    ort_cuda = False
    try:
        import onnxruntime
        ort_cuda = "CUDAExecutionProvider" in onnxruntime.get_available_providers()
    except Exception:
        pass
    if gpu or ort_cuda:
        devices.append({"id": "cuda", "label": f"GPU · {gpu}" if gpu else "GPU (ONNX)",
                        "torch": bool(gpu), "onnx": ort_cuda})
    devices[0]["label"] = f"auto ({'GPU' if gpu or ort_cuda else 'CPU'})"
    return devices


def check_model(mc: ModelConfig) -> dict:
    """Stages 1-2 only: no weights downloaded, no model code executed. Safe for the /api/model/check endpoint."""
    info = inspect_model(mc)
    backend = choose_backend(info, mc)
    warnings = []
    if backend == "infer_py" and not mc.trusted(mc.id):
        raise ModelValidationError(_untrusted_msg(mc), "trust")
    if info.source == "hub" and info.pipeline_tag is None:
        warnings.append("repo ไม่ได้ระบุ pipeline_tag; ตรวจจากไฟล์แทน")
    return {"ok": True, "model_id": info.model_id, "source": info.source, "backend": backend,
            "pipeline_tag": info.pipeline_tag, "model_type": info.model_type,
            "gated": bool(info.gated), "warnings": warnings}


# --------------------------------------------------------------------------------------------
# Stage 3-4: load and smoke test
# --------------------------------------------------------------------------------------------
class Engine:
    """A loaded model. ``transcribe`` takes mono float32 samples at ``sample_rate``."""

    model_id: str
    backend: str
    sample_rate: int
    device: str
    supports_stream: bool = False
    max_chunk_seconds: Optional[float] = None   # the model's own limit; the smaller of this and config wins

    def transcribe(self, wav: np.ndarray) -> dict:  # -> {"text": str, "syllables": [{"start","end","text"}]}
        raise NotImplementedError

    def new_stream(self):
        raise NotImplementedError

    def describe(self) -> dict:
        return {"model_id": self.model_id, "backend": self.backend, "sample_rate": self.sample_rate,
                "device": self.device, "streaming": self.supports_stream}


def _device(mc: ModelConfig, backend: str) -> str:
    """auto -> cuda when this backend can use a GPU here, else cpu. Explicit cuda without one is an error."""
    if backend == "nemo_onnx":
        import onnxruntime
        has_gpu = "CUDAExecutionProvider" in onnxruntime.get_available_providers()
        why = "onnxruntime ไม่มี CUDAExecutionProvider (ต้องติดตั้ง onnxruntime-gpu)"
    elif backend == "ctranslate2":
        import ctranslate2
        has_gpu = ctranslate2.get_cuda_device_count() > 0
        why = "CTranslate2 มองไม่เห็น CUDA GPU"
    else:
        import torch
        has_gpu = torch.cuda.is_available()
        why = "torch มองไม่เห็น CUDA GPU"
    if mc.device == "cuda" and not has_gpu:
        raise ModelValidationError(f"เลือก device = cuda แต่ {why}", "device")
    if mc.device == "auto":
        return "cuda" if has_gpu else "cpu"
    return mc.device


def _download(info: ModelInfo, mc: ModelConfig, allow_patterns: Optional[list[str]] = None) -> str:
    if info.local_dir:
        return info.local_dir
    from huggingface_hub import snapshot_download
    from huggingface_hub.utils import GatedRepoError
    try:
        return snapshot_download(info.model_id, revision=mc.revision, token=mc.token, allow_patterns=allow_patterns,
                                 local_dir=local_model_dir(info.model_id))
    except GatedRepoError:
        raise ModelValidationError(
            f"ไม่มีสิทธิ์ดาวน์โหลด '{info.model_id}' (gated): กดยอมรับเงื่อนไขที่ https://huggingface.co/{info.model_id} "
            "แล้วตั้ง model.hf_token / env HF_TOKEN หรือรัน `huggingface-cli login`", "access")
    except Exception as e:
        raise ModelValidationError(f"ดาวน์โหลดโมเดลไม่สำเร็จ: {e}", "download")


class InferPyEngine(Engine):
    backend = "infer_py"

    def __init__(self, model_id: str, folder: str, mc: ModelConfig, device: str):
        self.model_id, self.device = model_id, device
        path = Path(folder) / "infer.py"
        name = f"_asr_infer_{uuid.uuid4().hex[:8]}"
        try:
            spec = importlib.util.spec_from_file_location(name, path)
            module = importlib.util.module_from_spec(spec)
            sys.modules[name] = module
            spec.loader.exec_module(module)
        except Exception as e:
            raise ModelValidationError(f"import infer.py ของโมเดลไม่ได้: {e}", "load")
        Model = getattr(module, "Model", None)
        if Model is None or not callable(getattr(Model, "load", None)) or not callable(getattr(Model, "transcribe", None)):
            raise ModelValidationError("infer.py ไม่มีคลาส Model ที่มีเมธอด load() และ transcribe()", "load")

        cfg = _read_local_config(Path(folder))
        self.sample_rate = int(cfg.get("sample_rate") or getattr(module, "SR", 16000))
        weights = str(mc.options.get("weights", "fp32"))
        try:
            self.model = Model.load(folder, device=device, weights=weights)
        except Exception as e:
            raise ModelValidationError(f"โหลด weights ไม่สำเร็จ: {type(e).__name__}: {e}", "load")
        self.supports_stream = callable(getattr(self.model, "stream", None))

    def transcribe(self, wav: np.ndarray) -> dict:
        r = self.model.transcribe(wav)
        return {"text": r.get("text", ""), "syllables": r.get("syllables", [])}

    def new_stream(self):
        return self.model.stream()


class NemoOnnxEngine(Engine):
    """NeMo RNN-T exported to ONNX (geniustree/pruksa). Offline (bidirectional) model: no live streaming."""
    backend = "nemo_onnx"
    supports_stream = False
    max_chunk_seconds = 28.0   # Pruksa: bidirectional attention degrades past ~30 s; it chunks at 24 s (max 28 s)

    def __init__(self, model_id: str, folder: str, files: dict, device: str):
        self.model_id, self.device, self.sample_rate = model_id, device, nemo_onnx.SR
        try:
            self.model = nemo_onnx.NemoRnntOnnx(folder, files, device)
        except Exception as e:
            raise ModelValidationError(f"โหลด ONNX ไม่สำเร็จ: {type(e).__name__}: {e}", "load")

    def transcribe(self, wav: np.ndarray) -> dict:
        return self.model.transcribe(wav)


class CTranslate2Engine(Engine):
    """Whisper converted to CTranslate2, run with faster-whisper. Offline: no live streaming.

    options: language (default "th"), compute_type (default "default" = the stored type),
    beam_size (default 5), vad_filter (default false), transcribe_kwargs (passed to
    WhisperModel.transcribe as is).
    """
    backend = "ctranslate2"
    supports_stream = False
    max_chunk_seconds = 30.0   # one Whisper window

    def __init__(self, model_id: str, folder: str, mc: ModelConfig, device: str):
        self.model_id, self.device, self.sample_rate = model_id, device, 16000
        opts = mc.options
        try:
            from faster_whisper import WhisperModel
            self.model = WhisperModel(folder, device=device, compute_type=str(opts.get("compute_type", "default")))
        except Exception as e:
            raise ModelValidationError(f"CTranslate2 โหลดโมเดลไม่สำเร็จ: {type(e).__name__}: {e}", "load")
        self.sample_rate = int(getattr(self.model.feature_extractor, "sampling_rate", 16000) or 16000)
        self.kwargs = {"language": opts.get("language", "th"), "beam_size": int(opts.get("beam_size", 5)),
                       "vad_filter": bool(opts.get("vad_filter", False)),
                       **dict(opts.get("transcribe_kwargs") or {})}

    def transcribe(self, wav: np.ndarray) -> dict:
        segments, _ = self.model.transcribe(wav, **self.kwargs)
        syllables = [{"start": round(s.start, 2), "end": round(s.end, 2), "text": s.text.strip()}
                     for s in segments if s.text.strip()]
        return {"text": "".join(s["text"] for s in syllables), "syllables": syllables}


class TransformersEngine(Engine):
    backend = "transformers"
    supports_stream = False

    def __init__(self, model_id: str, folder: str, mc: ModelConfig, device: str):
        self.model_id, self.device = model_id, device
        try:
            from transformers import pipeline
            self.pipe = pipeline(ASR_TASK, model=folder, device=0 if device == "cuda" else -1)
        except Exception as e:
            raise ModelValidationError(f"transformers โหลดโมเดลไม่สำเร็จ: {type(e).__name__}: {e}", "load")
        fe = getattr(self.pipe, "feature_extractor", None)
        self.sample_rate = int(getattr(fe, "sampling_rate", 16000) or 16000)
        self.generate_kwargs = dict(mc.options.get("generate_kwargs") or {})

    def transcribe(self, wav: np.ndarray) -> dict:
        kw = {"generate_kwargs": self.generate_kwargs} if self.generate_kwargs and self.pipe.type == "seq2seq_whisper" else {}
        r = self.pipe({"raw": wav, "sampling_rate": self.sample_rate}, **kw)
        return {"text": (r.get("text") or "").strip(), "syllables": []}


def _smoke_test(engine: Engine) -> None:
    rng = np.random.default_rng(0)
    wav = (rng.standard_normal(engine.sample_rate) * 0.003).astype(np.float32)
    try:
        r = engine.transcribe(wav)
    except Exception as e:
        raise ModelValidationError(f"smoke test ล้มเหลว (ถอดเสียงทดสอบไม่ได้): {type(e).__name__}: {e}", "smoke_test")
    if not isinstance(r, dict) or not isinstance(r.get("text"), str):
        raise ModelValidationError("smoke test ล้มเหลว: ผลลัพธ์ไม่มีฟิลด์ text", "smoke_test")
    if engine.supports_stream:
        try:
            s = engine.new_stream()
            s.feed(wav)
            s.finish()
        except Exception as e:
            log.warning("streaming smoke test failed, disabling streaming: %s", e)
            engine.supports_stream = False


def load_engine(mc: ModelConfig, progress: Callable[[str], None] = lambda s: None) -> Engine:
    """Run every validation stage and return a ready Engine, or raise ModelValidationError."""
    progress("ตรวจสอบโมเดล")
    info = inspect_model(mc)
    backend = choose_backend(info, mc)
    log.info("model %s -> backend %s (source: %s)", mc.id, backend, info.source)
    device = _device(mc, backend)

    if backend == "infer_py":
        if not mc.trusted(mc.id):
            raise ModelValidationError(_untrusted_msg(mc), "trust")
        weights = INFER_PY_WEIGHTS[str(mc.options.get("weights", "fp32"))]
        progress("ดาวน์โหลดโมเดล")
        folder = _download(info, mc, ["infer.py", "config.json", weights, "*.md", "LICENSE*", "NOTICE"])
        progress("โหลดโมเดล")
        engine: Engine = InferPyEngine(mc.id, folder, mc, device)
    elif backend == "nemo_onnx":
        files, _ = nemo_onnx.find_files(info.files, mc.options.get("onnx_variant"))
        pattern = f"{files['dir']}/*" if files["dir"] else "*.onnx*"
        progress("ดาวน์โหลดโมเดล")
        folder = _download(info, mc, [pattern, "tokens.txt", "*.json", "*.md", "LICENSE*", "NOTICE"])
        progress("โหลดโมเดล")
        engine = NemoOnnxEngine(mc.id, folder, files, device)
    elif backend == "ctranslate2":
        progress("ดาวน์โหลดโมเดล")
        folder = _download(info, mc, ["model.bin", "*.json", "vocabulary.txt", "*.md", "LICENSE*"])
        progress("โหลดโมเดล")
        engine = CTranslate2Engine(mc.id, folder, mc, device)
    else:
        progress("ดาวน์โหลดโมเดล")
        folder = _download(info, mc, ["*.json", "*.txt", "*.model", "*.safetensors", "*.py", "*.tiktoken"]
                           if any(f.endswith(".safetensors") for f in info.files) else None)
        progress("โหลดโมเดล")
        engine = TransformersEngine(mc.id, folder, mc, device)

    if mc.smoke_test:
        progress("ทดสอบโมเดล")
        _smoke_test(engine)
    return engine


# --------------------------------------------------------------------------------------------
# Runtime holder: one engine at a time, swapped safely on reload
# --------------------------------------------------------------------------------------------
class ModelManager:
    def __init__(self):
        self.engine: Optional[Engine] = None
        self.status = "idle"            # idle | loading | ready | error
        self.step = ""
        self.error: Optional[dict] = None
        self.config: Optional[ModelConfig] = None
        self.loading: Optional[dict] = None
        self.lock = threading.Lock()    # serialises inference (the models are not thread-safe)
        self._load_lock = threading.Lock()

    def load(self, mc: ModelConfig) -> None:
        """Blocking. Keeps the previous engine if the new one fails validation."""
        with self._load_lock:
            self.status, self.error = "loading", None

            def progress(step):
                self.step = step
                log.info("[%s] %s", mc.id, step)

            try:
                engine = load_engine(mc, progress)
            except ModelValidationError as e:
                log.error("model '%s' rejected at stage %s: %s", mc.id, e.stage, e)
                self.error = {"model_id": mc.id, "stage": e.stage, "message": str(e)}
            except Exception as e:  # unexpected: still report, never crash the server
                log.exception("model '%s' failed to load", mc.id)
                self.error = {"model_id": mc.id, "stage": "load", "message": f"{type(e).__name__}: {e}"}
            else:
                with self.lock:
                    self.engine, self.config = engine, mc
                log.info("model ready: %s", engine.describe())
            self.status = "ready" if self.engine else "error"
            self.step = ""

    def load_async(self, mc: ModelConfig) -> None:
        self.status, self.step, self.error = "loading", "เริ่มโหลด", None   # visible at once, before the thread runs
        self.loading = {"model_id": mc.id, "device": mc.device}
        threading.Thread(target=self.load, args=(mc,), daemon=True, name="model-loader").start()

    def describe(self) -> dict:
        return {"status": self.status, "step": self.step, "error": self.error,
                "loading": self.loading if self.status == "loading" else None,
                "model": self.engine.describe() if self.engine else None}

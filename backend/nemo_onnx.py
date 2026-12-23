"""NeMo FastConformer RNN-T exported to ONNX (encoder + decoder_joint + tokens.txt), e.g. geniustree/pruksa.

Runs on onnxruntime only: no NeMo, no torch. It reproduces NeMo's AudioToMelSpectrogramPreprocessor
(pre-emphasis 0.97, 25 ms Hann window, 10 ms hop, n_fft 512, Slaney mel, log(x + 2^-24),
per-feature normalisation) and decodes the RNN-T greedily.
"""
from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Optional

import numpy as np

SR = 16000
N_FFT, WIN, HOP = 512, 400, 160
PREEMPH = 0.97
LOG_GUARD = 2.0 ** -24
MAX_SYMBOLS_PER_FRAME = 10

_ENC_RE = re.compile(r"(^|/)[^/]*encoder[^/]*\.onnx$")
_DEC_RE = re.compile(r"(^|/)[^/]*decoder_joint[^/]*\.onnx$")


# ----------------------------------------------------------------------------------- file discovery
def find_files(files: list[str], variant: Optional[str] = None) -> tuple[Optional[dict], Optional[str]]:
    """Find an encoder / decoder_joint / tokens.txt triple in one folder of the repo.

    Returns (files, None) or (None, why not). ``variant`` (e.g. "int8") picks among several exports."""
    encoders = [f for f in files if _ENC_RE.search(f)]
    if not encoders:
        return None, "ไม่มีไฟล์ *encoder*.onnx"
    found = []
    for enc in encoders:
        folder = enc.rsplit("/", 1)[0] if "/" in enc else ""
        prefix = f"{folder}/" if folder else ""
        decs = [f for f in files if _DEC_RE.search(f) and f.startswith(prefix) and "/" not in f[len(prefix):]]
        tokens = f"{prefix}tokens.txt"
        if decs and tokens in files:
            # pair the decoder that shares the encoder's suffix (e.g. _int8) when there are several
            suffix = Path(enc).stem.replace("encoder", "")
            dec = next((d for d in decs if Path(d).stem.replace("decoder_joint", "") == suffix), decs[0])
            found.append({"dir": folder, "encoder": enc, "decoder_joint": dec, "tokens": tokens})
    if not found:
        return None, "มี encoder.onnx แต่ไม่มี decoder_joint*.onnx และ tokens.txt ในโฟลเดอร์เดียวกัน"
    if variant:
        pick = [f for f in found if variant in f["encoder"]]
        if not pick:
            return None, f"ไม่มี ONNX แบบ '{variant}' (มี: {', '.join(f['encoder'] for f in found)})"
        found = pick
    return found[0], None


# ----------------------------------------------------------------------------------- features
def _hz_to_mel(f):
    f = np.asarray(f, dtype=np.float64)
    f_sp, min_log_hz = 200.0 / 3, 1000.0
    min_log_mel, logstep = min_log_hz / f_sp, np.log(6.4) / 27.0
    return np.where(f >= min_log_hz, min_log_mel + np.log(np.maximum(f, 1e-10) / min_log_hz) / logstep, f / f_sp)


def _mel_to_hz(m):
    m = np.asarray(m, dtype=np.float64)
    f_sp, min_log_hz = 200.0 / 3, 1000.0
    min_log_mel, logstep = min_log_hz / f_sp, np.log(6.4) / 27.0
    return np.where(m >= min_log_mel, min_log_hz * np.exp(logstep * (m - min_log_mel)), f_sp * m)


def slaney_mel_filters(sr: int, n_fft: int, n_mels: int) -> np.ndarray:
    """Same as librosa.filters.mel(sr, n_fft, n_mels) with its defaults (Slaney scale and area norm)."""
    fft_freqs = np.linspace(0, sr / 2, 1 + n_fft // 2)
    mel_f = _mel_to_hz(np.linspace(_hz_to_mel(0.0), _hz_to_mel(sr / 2), n_mels + 2))
    fdiff = np.diff(mel_f)
    ramps = mel_f[:, None] - fft_freqs[None, :]
    lower = -ramps[:-2] / fdiff[:-1, None]
    upper = ramps[2:] / fdiff[1:, None]
    weights = np.maximum(0, np.minimum(lower, upper))
    weights *= (2.0 / (mel_f[2:] - mel_f[:-2]))[:, None]
    return weights.astype(np.float32)


class Features:
    def __init__(self, n_mels: int = 80, normalize: str = "per_feature"):
        self.n_mels, self.normalize = n_mels, normalize
        self.fb = slaney_mel_filters(SR, N_FFT, n_mels)              # [n_mels, 257]
        win = np.hanning(WIN).astype(np.float32)                     # symmetric, as torch periodic=False
        off = (N_FFT - WIN) // 2
        self.window = np.zeros(N_FFT, np.float32)
        self.window[off:off + WIN] = win                              # torch.stft centres the window in n_fft

    def __call__(self, wav: np.ndarray) -> tuple[np.ndarray, int]:
        """mono float32 at 16 kHz -> ([n_mels, frames] float32, valid frames).

        As NeMo: the valid length is len // hop (one frame fewer than the STFT gives); statistics use
        only valid frames and the rest are zeroed."""
        x = np.asarray(wav, np.float32)
        x = np.concatenate([x[:1], x[1:] - PREEMPH * x[:-1]])
        x = np.pad(x, (N_FFT // 2, N_FFT // 2))                       # center=True, constant padding
        n = 1 + (len(x) - N_FFT) // HOP
        frames = np.lib.stride_tricks.as_strided(x, (n, N_FFT), (x.strides[0] * HOP, x.strides[0]))
        power = np.abs(np.fft.rfft(frames * self.window, n=N_FFT)) ** 2
        mel = np.log(power @ self.fb.T + LOG_GUARD).T                 # [n_mels, frames]
        valid = max(1, min(n, len(wav) // HOP))
        if self.normalize == "per_feature":
            v = mel[:, :valid]
            mean = v.mean(axis=1, keepdims=True)
            std = v.std(axis=1, ddof=1, keepdims=True) if valid > 1 else np.zeros_like(mean)
            mel = (mel - mean) / (std + 1e-5)
        mel[:, valid:] = 0.0
        return mel.astype(np.float32), valid


# ----------------------------------------------------------------------------------- model
_SARA_AM = re.compile("\u0e4d\u0e32")


def _clean(text: str) -> str:
    return re.sub(r"\s+", " ", _SARA_AM.sub("\u0e33", text)).strip()


class NemoRnntOnnx:
    def __init__(self, folder: str, files: dict, device: str = "cpu"):
        import onnxruntime as ort

        root = Path(folder)
        providers = ["CPUExecutionProvider"]
        if device == "cuda" and "CUDAExecutionProvider" in ort.get_available_providers():
            providers.insert(0, "CUDAExecutionProvider")
        opts = ort.SessionOptions()
        opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
        self.enc = ort.InferenceSession(str(root / files["encoder"]), opts, providers=providers)
        self.dec = ort.InferenceSession(str(root / files["decoder_joint"]), opts, providers=providers)

        self.vocab = {}
        for line in (root / files["tokens"]).read_text(encoding="utf-8").splitlines():
            piece, _, idx = line.rpartition(" ")
            if piece or idx:
                self.vocab[int(idx)] = piece if piece else " "
        self.blank = max(self.vocab)                                  # NeMo puts <blk> last
        if self.vocab[self.blank] not in ("<blk>", "<blank>"):
            raise ValueError(f"tokens.txt: token สุดท้ายต้องเป็น <blk> (ได้ {self.vocab[self.blank]!r})")

        n_mels, normalize = 80, "per_feature"
        summary = root / (f"{files['dir']}/" if files["dir"] else "") / "export_summary.json"
        if summary.is_file():
            try:
                s = json.loads(summary.read_text(encoding="utf-8"))
                n_mels, normalize = int(s.get("n_mels", n_mels)), s.get("normalize", normalize)
            except Exception:
                pass
        enc_in = self.enc.get_inputs()
        if len(enc_in) != 2:
            raise ValueError(f"encoder ต้องมี 2 inputs (audio_signal, length) แต่มี {[i.name for i in enc_in]}")
        feat_dim = enc_in[0].shape[1]
        if isinstance(feat_dim, int):
            n_mels = feat_dim
        self.enc_names = [i.name for i in enc_in]
        self.len_dtype = np.int64 if "int64" in enc_in[1].type else np.int32
        self.features = Features(n_mels, normalize)

        dec_in = {i.name: i for i in self.dec.get_inputs()}
        need = {"encoder_outputs", "targets", "target_length", "input_states_1", "input_states_2"}
        if not need <= set(dec_in):
            raise ValueError(f"decoder_joint ต้องมี inputs {sorted(need)} แต่มี {sorted(dec_in)}")
        st = dec_in["input_states_1"].shape
        self.state_shape = (st[0] if isinstance(st[0], int) else 1, 1, st[2] if isinstance(st[2], int) else 640)

    def transcribe(self, wav: np.ndarray) -> dict:
        feats, n_frames = self.features(wav)
        enc_out, enc_len = self.enc.run(None, {self.enc_names[0]: feats[None],
                                               self.enc_names[1]: np.array([n_frames], self.len_dtype)})[:2]
        T = int(enc_len[0])
        frame_sec = HOP / SR * (n_frames / max(T, 1))                # ~0.08 s with 8x subsampling

        s1 = np.zeros(self.state_shape, np.float32)
        s2 = np.zeros(self.state_shape, np.float32)
        last = self.blank
        toks: list[tuple[int, int]] = []                              # (token id, encoder frame)
        one = np.array([1], np.int32)
        for t in range(T):
            frame = enc_out[:, :, t:t + 1]
            for _ in range(MAX_SYMBOLS_PER_FRAME):
                logits, _, n1, n2 = self.dec.run(None, {
                    "encoder_outputs": frame, "targets": np.array([[last]], np.int32),
                    "target_length": one, "input_states_1": s1, "input_states_2": s2})
                k = int(np.argmax(logits.reshape(-1)))
                if k == self.blank:
                    break
                toks.append((k, t))
                last, s1, s2 = k, n1, n2

        pieces, space = [], ""
        for i, (k, t) in enumerate(toks):
            p = self.vocab.get(k, "")
            if p.startswith("<") and p.endswith(">"):
                continue
            text = _SARA_AM.sub("\u0e33", p.replace("\u2581", " "))
            if not text.strip():                  # a lone word boundary: carry it to the next piece
                space = " "
                continue
            start = round(t * frame_sec, 2)
            end = round((toks[i + 1][1] if i + 1 < len(toks) else t + 1) * frame_sec, 2)
            pieces.append({"start": start, "end": max(end, round(start + frame_sec, 2)),
                           "text": (space if pieces else "") + (text.lstrip() if not pieces else text)})
            space = ""
        return {"text": _clean("".join(p["text"] for p in pieces)), "syllables": pieces}

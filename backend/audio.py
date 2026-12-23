"""Audio decoding, resampling and splitting long clips."""
from __future__ import annotations

import io
from math import gcd

import numpy as np


class AudioError(Exception):
    pass


def decode(data: bytes) -> tuple[np.ndarray, int]:
    """Bytes of a WAV / FLAC / OGG file -> (mono float32 samples, sample rate).

    The browser front end already converts every format (mp3, m4a, webm, ...) to 16 kHz WAV, so the
    server does not need ffmpeg."""
    import soundfile as sf
    try:
        wav, sr = sf.read(io.BytesIO(data), dtype="float32", always_2d=True)
    except Exception as e:
        raise AudioError(f"อ่านไฟล์เสียงไม่ได้ (รองรับ WAV/FLAC/OGG ฝั่ง server; หน้าเว็บจะแปลงไฟล์อื่นให้อัตโนมัติ): {e}")
    if wav.size == 0:
        raise AudioError("ไฟล์เสียงว่างเปล่า")
    return wav.mean(axis=1).astype(np.float32), int(sr)


def resample(wav: np.ndarray, sr: int, target: int) -> np.ndarray:
    if sr == target:
        return wav
    from scipy.signal import resample_poly
    g = gcd(sr, target)
    return resample_poly(wav, target // g, sr // g).astype(np.float32)


def split(wav: np.ndarray, sr: int, max_seconds: float) -> list[tuple[int, np.ndarray]]:
    """Split into pieces of at most ``max_seconds``, cutting at the quietest 100 ms in each piece's
    last 5 seconds so words are less likely to be cut. Returns [(start_sample, samples), ...]."""
    max_len = int(max_seconds * sr)
    if len(wav) <= max_len:
        return [(0, wav)]
    out, start, win = [], 0, int(0.1 * sr)
    search = min(int(5 * sr), max_len // 2)
    while len(wav) - start > max_len:
        lo, hi = start + max_len - search, start + max_len
        seg = wav[lo:hi]
        n = len(seg) // win
        energy = (seg[: n * win].reshape(n, win) ** 2).mean(axis=1)
        cut = lo + int(np.argmin(energy)) * win + win // 2
        out.append((start, wav[start:cut]))
        start = cut
    out.append((start, wav[start:]))
    return out

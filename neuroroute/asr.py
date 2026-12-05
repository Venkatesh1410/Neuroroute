"""Speech to text.

Uploaded audio is transcribed with faster-whisper when that package and its
model are available. The one bundled clip also has a transcript checked on
the machine that built this repo, used only if the acoustic model cannot
load. The rehearsal study does not go through this module: it passes a clean
transcript into the ASR node and labels it as such.
"""

from __future__ import annotations

import hashlib
import json
import wave
from functools import lru_cache
from pathlib import Path

import numpy as np

ASSETS = Path(__file__).resolve().parent / "assets"
CACHE_PATH = ASSETS / "asr_cache.json"


def _load_cache() -> dict[str, str]:
    if not CACHE_PATH.exists():
        return {}
    return json.loads(CACHE_PATH.read_text())


def fingerprint(payload: bytes) -> str:
    return hashlib.sha256(payload).hexdigest()


def _wav_to_16k(payload: bytes) -> np.ndarray | None:
    try:
        with wave.open(__import__("io").BytesIO(payload)) as handle:
            rate = handle.getframerate()
            channels = handle.getnchannels()
            width = handle.getsampwidth()
            frames = handle.readframes(handle.getnframes())
    except (wave.Error, EOFError):
        return None
    if width != 2:
        return None
    audio = np.frombuffer(frames, dtype=np.int16).astype(np.float32) / 32768.0
    if channels > 1:
        audio = audio.reshape(-1, channels).mean(axis=1)
    if rate != 16000 and len(audio):
        n = int(len(audio) * 16000 / rate)
        audio = np.interp(np.linspace(0, len(audio) - 1, n), np.arange(len(audio)), audio)
    return audio.astype(np.float32)


@lru_cache(maxsize=1)
def _model():
    from faster_whisper import WhisperModel

    return WhisperModel("tiny.en", device="cpu", compute_type="int8")


def transcribe(payload: bytes) -> dict:
    if not payload or len(payload) > 2_000_000:
        return {"text": "", "engine": "none", "note": "No audio, or the clip is over 2 MB."}
    try:
        model = _model()
        audio = _wav_to_16k(payload)
        if audio is not None and len(audio):
            segments, _info = model.transcribe(audio, language="en")
        else:
            # WebM and MP3 go through the library's decoder when PyAV accepts them.
            import tempfile

            suffix = ".audio"
            with tempfile.NamedTemporaryFile(suffix=suffix) as handle:
                handle.write(payload)
                handle.flush()
                segments, _info = model.transcribe(handle.name, language="en")
        text = " ".join(part.text.strip() for part in segments).strip()
        if text:
            return {"text": text, "engine": "faster-whisper", "note": "Transcribed on this host with the tiny English model."}
    except Exception:
        pass
    cached = _load_cache().get(fingerprint(payload))
    if cached:
        return {
            "text": cached,
            "engine": "checked-cache",
            "note": "The acoustic model is not loaded. This bundled clip uses a transcript already checked with faster-whisper tiny.en.",
        }
    return {
        "text": "",
        "engine": "none",
        "note": "This clip was not transcribed. Install faster-whisper to hear uploads; the bundled clip is the one with a checked transcript.",
    }

"""Medical audio dictation preparation for MedGemma E4B (16 kHz mono WAV, <= 30s)."""

from __future__ import annotations

import base64
import io
import wave
from typing import Any

import numpy as np


def prepare_e4b_audio_wav(raw_wav_bytes: bytes, max_seconds: float = 30.0) -> dict[str, Any]:
    """Resample/convert an input WAV to 16 kHz mono 16-bit PCM and trim to <= max_seconds."""
    with wave.open(io.BytesIO(raw_wav_bytes), "rb") as wf:
        n_channels = wf.getnchannels()
        sampwidth = wf.getsampwidth()
        framerate = wf.getframerate()
        n_frames = wf.getnframes()
        pcm = wf.readframes(n_frames)

    if sampwidth == 1:
        samples = (np.frombuffer(pcm, dtype=np.uint8).astype(np.float32) - 128.0) / 128.0
    elif sampwidth == 2:
        samples = np.frombuffer(pcm, dtype=np.int16).astype(np.float32) / 32768.0
    elif sampwidth == 4:
        samples = np.frombuffer(pcm, dtype=np.int32).astype(np.float32) / 2147483648.0
    else:
        raise ValueError(f"Unsupported WAV sample width: {sampwidth} bytes")

    if n_channels > 1:
        samples = samples.reshape(-1, n_channels).mean(axis=1)

    if framerate != 16000 and len(samples) > 0:
        target_len = max(1, int(round(len(samples) * 16000.0 / framerate)))
        x_old = np.linspace(0.0, 1.0, num=len(samples), endpoint=False)
        x_new = np.linspace(0.0, 1.0, num=target_len, endpoint=False)
        samples = np.interp(x_new, x_old, samples).astype(np.float32)

    max_frames = int(max_seconds * 16000)
    trimmed = len(samples) > max_frames
    if trimmed:
        samples = samples[:max_frames]

    pcm_i16 = np.clip(samples * 32767.0, -32768, 32767).astype(np.int16)

    out_buf = io.BytesIO()
    with wave.open(out_buf, "wb") as out_wf:
        out_wf.setnchannels(1)
        out_wf.setsampwidth(2)
        out_wf.setframerate(16000)
        out_wf.writeframes(pcm_i16.tobytes())

    out_bytes = out_buf.getvalue()
    b64 = base64.b64encode(out_bytes).decode("ascii")
    duration_sec = round(len(pcm_i16) / 16000.0, 2)

    return {
        "wav_base64": b64,
        "data_url": f"data:audio/wav;base64,{b64}",
        "sample_rate": 16000,
        "channels": 1,
        "duration_seconds": duration_sec,
        "trimmed_to_max": trimmed,
    }

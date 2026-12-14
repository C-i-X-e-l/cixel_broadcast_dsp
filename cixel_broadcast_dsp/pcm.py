"""PCM byte-buffer encode/decode helpers (s16le, s24le, s32le, f32le, u8)."""

from __future__ import annotations

import numpy as np


def bytes_per_sample(pcm_format: str) -> int:
    fmt = pcm_format.lower()
    if fmt in ("f32le", "pcm_f32le", "s32le", "pcm_s32le"):
        return 4
    if fmt in ("s24le", "pcm_s24le"):
        return 3
    if fmt in ("s16le", "pcm_s16le"):
        return 2
    if fmt in ("u8", "pcm_u8"):
        return 1
    raise ValueError(f"Unsupported PCM format: {pcm_format!r}")


def decode_pcm(data: bytes, pcm_format: str, channels: int = 2) -> np.ndarray:
    """Decode raw interleaved PCM bytes into a contiguous float32 array of shape ``(frames, channels)``."""
    fmt = pcm_format.lower()
    if not data:
        return np.zeros((0, channels), dtype=np.float32)

    if fmt in ("f32le", "pcm_f32le"):
        arr = np.frombuffer(data, dtype="<f4").astype(np.float32, copy=True)
    elif fmt in ("s16le", "pcm_s16le"):
        arr = np.frombuffer(data, dtype="<i2").astype(np.float32) / 32768.0
    elif fmt in ("s32le", "pcm_s32le"):
        arr = np.frombuffer(data, dtype="<i4").astype(np.float32) / 2147483648.0
    elif fmt in ("s24le", "pcm_s24le"):
        raw = np.frombuffer(data, dtype=np.uint8)
        usable = (len(raw) // (3 * channels)) * 3 * channels
        raw = raw[:usable].reshape(-1, 3)
        packed = np.zeros((raw.shape[0], 4), dtype=np.uint8)
        packed[:, 1:4] = raw
        arr = (packed.view("<i4").reshape(-1).astype(np.float32)) / 2147483648.0
    elif fmt in ("u8", "pcm_u8"):
        arr = (np.frombuffer(data, dtype=np.uint8).astype(np.float32) - 128.0) / 128.0
    else:
        raise ValueError(f"Unsupported PCM format: {pcm_format!r}")

    frames = arr.size // channels
    return np.ascontiguousarray(arr[: frames * channels].reshape(frames, channels), dtype=np.float32)


def encode_pcm(samples: np.ndarray, pcm_format: str) -> bytes:
    """Encode a float32 array of shape ``(frames, channels)`` back into raw interleaved PCM bytes."""
    fmt = pcm_format.lower()
    flat = np.ascontiguousarray(samples, dtype=np.float32).reshape(-1)
    if flat.size == 0:
        return b""

    if fmt in ("f32le", "pcm_f32le"):
        return flat.astype("<f4", copy=False).tobytes()
    clipped = np.clip(flat, -1.0, 1.0)
    if fmt in ("s16le", "pcm_s16le"):
        scaled = np.clip(np.round(clipped * 32767.0), -32768, 32767).astype("<i2")
        return scaled.tobytes()
    if fmt in ("s32le", "pcm_s32le"):
        scaled = np.clip(np.round(clipped * 2147483647.0), -2147483648, 2147483647).astype("<i4")
        return scaled.tobytes()
    if fmt in ("s24le", "pcm_s24le"):
        scaled = np.clip(np.round(clipped * 8388607.0), -8388608, 8388607).astype("<i4")
        raw = scaled.view(np.uint8).reshape(-1, 4)[:, :3]
        return raw.tobytes()
    if fmt in ("u8", "pcm_u8"):
        scaled = np.clip(np.round(clipped * 127.0 + 128.0), 0, 255).astype(np.uint8)
        return scaled.tobytes()
    raise ValueError(f"Unsupported PCM format: {pcm_format!r}")

"""Music Assistant post-crossfade PCM stream adapter with live parameter hot-reload."""

from __future__ import annotations

import asyncio
import logging
from collections.abc import AsyncGenerator
from dataclasses import replace
from typing import Any

from .ma_config import resolve_player_broadcast_config
from .native_bridge import BroadcastDspEngine
from .pcm import bytes_per_sample

LOGGER = logging.getLogger(__name__)


def _pcm_format_string(pcm_format: Any) -> str:
    """Normalize a Music Assistant AudioFormat or string into a PCM format identifier."""
    if isinstance(pcm_format, str):
        return pcm_format.lower()
    content_type = getattr(pcm_format, "content_type", None)
    if content_type is not None:
        val = getattr(content_type, "value", None) or str(content_type)
        val_l = str(val).lower()
        if val_l.startswith("pcm_"):
            return val_l
        if val_l in ("f32le", "s16le", "s24le", "s32le", "u8"):
            return val_l
    bit_depth = int(getattr(pcm_format, "bit_depth", 32) or 32)
    if bit_depth == 16:
        return "s16le"
    if bit_depth == 24:
        return "s24le"
    return "f32le"


async def wrap_broadcast_dsp_stream(
    mass: Any,
    player_id: str | None,
    audio_input: AsyncGenerator[bytes, None],
    pcm_format: Any,
    *,
    explicit_config: Any | None = None,
) -> AsyncGenerator[bytes, None]:
    """
    Wrap a post-crossfade raw PCM async generator with the stateful 7-band Rust DSP engine.

    - Runs once per continuous queue/source stream so synced output groups receive an
      identical phase-locked, gain-locked broadcast feed at 1x CPU cost.
    - Supports live mid-stream OFF <-> ON toggling and slider/preset morphing (~25 ms ramp)
      with zero clicks and zero stream/AirPlay restarts, even if playback started while disabled.
    - Preserves exact PCM frame boundaries even if upstream chunks are unaligned.
    """
    cfg = (
        explicit_config
        if explicit_config is not None
        else resolve_player_broadcast_config(mass, player_id)
    )
    # Only short-circuit permanently when a static explicit_config is disabled (offline/test use)
    if explicit_config is not None and not cfg.enabled:
        async for chunk in audio_input:
            yield chunk
        return

    sample_rate = int(getattr(pcm_format, "sample_rate", 44100) or 44100)
    channels = int(getattr(pcm_format, "channels", 2) or 2)
    fmt_str = _pcm_format_string(pcm_format)
    frame_bytes = bytes_per_sample(fmt_str) * channels

    engine: BroadcastDspEngine | None = None
    last_cfg = cfg
    remainder = bytearray()
    yielded_dry = False

    def _start_engine(active_cfg: Any, *, ramp_from_dry: bool) -> BroadcastDspEngine:
        if ramp_from_dry:
            # Start bypass_mix at 0.0 then immediately target enabled=True for click-free 25 ms fade-in
            dry_cfg = replace(active_cfg, enabled=False)
            eng = BroadcastDspEngine(sample_rate=sample_rate, config=dry_cfg)
            eng.update_config(active_cfg)
        else:
            eng = BroadcastDspEngine(sample_rate=sample_rate, config=active_cfg)
        LOGGER.info(
            "Activated 7-band broadcast processor for %s (preset=%s, drive=%+.1f dB, %d Hz %s %dch)",
            player_id or "stream",
            active_cfg.preset,
            active_cfg.final_drive_db,
            sample_rate,
            fmt_str,
            channels,
        )
        return eng

    try:
        if cfg.enabled:
            engine = _start_engine(cfg, ramp_from_dry=False)

        async for chunk in audio_input:
            if not chunk:
                continue

            # Live parameter hot-reload (catches global toggle/sliders/preset AND per-player overrides)
            if explicit_config is None:
                updated = resolve_player_broadcast_config(mass, player_id)
                if updated != last_cfg:
                    prev_enabled = last_cfg.enabled
                    last_cfg = updated
                    if engine is None and updated.enabled:
                        engine = _start_engine(updated, ramp_from_dry=yielded_dry)
                    elif engine is not None:
                        engine.update_config(updated)
                        if prev_enabled != updated.enabled:
                            LOGGER.info(
                                "Broadcast processor %s live for %s (preset=%s)",
                                "ENABLED" if updated.enabled else "BYPASSED",
                                player_id or "stream",
                                updated.preset,
                            )
                        else:
                            LOGGER.debug(
                                "Live-updated broadcast processor for %s (preset=%s, drive=%+.1f dB)",
                                player_id or "stream",
                                updated.preset,
                                updated.final_drive_db,
                            )

            # Zero-overhead passthrough while never yet enabled
            if engine is None:
                yielded_dry = True
                yield chunk
                continue

            if remainder:
                remainder.extend(chunk)
                data = bytes(remainder)
                remainder.clear()
            else:
                data = chunk

            usable = (len(data) // frame_bytes) * frame_bytes
            if usable < len(data):
                remainder.extend(data[usable:])
            if usable == 0:
                continue

            payload = data[:usable]
            # Rust cdylib releases GIL inside worker thread so asyncio loop never stalls
            processed = await asyncio.to_thread(
                engine.process_pcm_bytes, payload, fmt_str, channels
            )
            yield processed
    finally:
        if engine is not None:
            engine.close()

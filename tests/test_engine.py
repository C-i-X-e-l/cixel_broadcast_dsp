"""Tests for the Rust 7-band broadcast DSP core via the Python ctypes bridge and metering."""

from __future__ import annotations

import math

import numpy as np
import pytest

from cixel_broadcast_dsp import DEFAULT_PRESET, PRESETS, BroadcastDspConfig, BroadcastDspEngine
from cixel_broadcast_dsp.metering import analyze_audio, format_comparison_report
from cixel_broadcast_dsp.native_bridge import _CDspMetrics, _CDspParams, load_native_library
from cixel_broadcast_dsp.pcm import decode_pcm, encode_pcm


def _make_music_like_stereo(sr: int = 44100, seconds: float = 3.0) -> np.ndarray:
    t = np.arange(int(sr * seconds), dtype=np.float64) / sr
    rng = np.random.default_rng(123)
    env = 0.35 + 0.65 * np.exp(-((t % 0.5) / 0.08))
    l = env * (
        0.15 * np.sin(2.0 * math.pi * 55.0 * t)
        + 0.11 * np.sin(2.0 * math.pi * 120.0 * t)
        + 0.09 * np.sin(2.0 * math.pi * 500.0 * t)
        + 0.07 * np.sin(2.0 * math.pi * 2200.0 * t)
        + 0.03 * np.sin(2.0 * math.pi * 8000.0 * t)
        + 0.02 * rng.standard_normal(t.size)
    )
    r = env * (
        0.15 * np.sin(2.0 * math.pi * 55.0 * t)
        + 0.10 * np.sin(2.0 * math.pi * 120.0 * t)
        + 0.08 * np.sin(2.0 * math.pi * 505.0 * t)
        + 0.07 * np.sin(2.0 * math.pi * 2240.0 * t)
        + 0.03 * np.sin(2.0 * math.pi * 8100.0 * t)
        + 0.02 * rng.standard_normal(t.size)
    )
    return np.stack([l, r], axis=1).astype(np.float32)


@pytest.mark.parametrize("slug", sorted(PRESETS.keys()))
def test_all_builtin_presets_obey_true_peak_ceiling(slug: str) -> None:
    sr = 44100
    src = _make_music_like_stereo(sr, seconds=2.5)
    cfg = BroadcastDspConfig.from_preset(slug)

    with BroadcastDspEngine(sr, cfg) as eng:
        out = eng.process_array(src)
        m = eng.metrics()

    assert out.shape == src.shape
    assert np.all(np.isfinite(out))
    stats = analyze_audio(out, sr)
    # Allow tiny 0.15 dB measurement tolerance between 48-tap polyphase and FFT true-peak
    assert stats.true_peak_dbtp <= cfg.output_ceiling_dbtp + 0.15, (
        f"Preset {slug} exceeded ceiling {cfg.output_ceiling_dbtp} dBTP: got {stats.true_peak_dbtp:.2f}"
    )
    assert m.output_true_peak_dbtp <= cfg.output_ceiling_dbtp + 0.1


def test_preset_loudness_hierarchy() -> None:
    """Denser broadcast presets should produce higher integrated loudness than transparent."""
    sr = 44100
    src = _make_music_like_stereo(sr, seconds=3.5)
    lufs = {}
    for slug in ("transparent", "classic_fm", "modern_radio", "punchy_chr"):
        with BroadcastDspEngine(sr, BroadcastDspConfig.from_preset(slug)) as eng:
            lufs[slug] = analyze_audio(eng.process_array(src), sr).integrated_lufs

    assert lufs["transparent"] < lufs["classic_fm"] < lufs["modern_radio"] < lufs["punchy_chr"]


def test_bypass_mode_is_bit_transparent() -> None:
    sr = 44100
    src = _make_music_like_stereo(sr, seconds=0.5)
    cfg = BroadcastDspConfig.from_preset("modern_radio", {"enabled": False})

    with BroadcastDspEngine(sr, cfg) as eng:
        out = eng.process_array(src)

    assert np.allclose(out, src, atol=1e-6)


def test_live_parameter_morphing_has_no_clicks() -> None:
    sr = 44100
    t = np.arange(sr * 2, dtype=np.float64) / sr
    tone = (0.15 * np.sin(2.0 * math.pi * 440.0 * t)).astype(np.float32)
    src = np.stack([tone, tone], axis=1)

    with BroadcastDspEngine(sr, BroadcastDspConfig.from_preset("transparent")) as eng:
        part1 = eng.process_array(src[:sr])
        eng.update_config(BroadcastDspConfig.from_preset("modern_radio"))
        part2 = eng.process_array(src[sr:])

    combined = np.concatenate([part1, part2], axis=0)
    assert np.all(np.isfinite(combined))
    # Boundary sample step across live preset update must remain smooth (no full-scale pop)
    boundary_jump = float(np.max(np.abs(part2[0] - part1[-1])))
    assert boundary_jump < 0.25


def test_stereo_enhancer_widens_narrow_mids_and_anchors_bass() -> None:
    sr = 44100
    t = np.arange(sr * 2, dtype=np.float64) / sr
    # Narrow midrange stereo (1 kHz + slight stereo offset) + wide 60 Hz sub bass
    mid = 0.14 * np.sin(2.0 * math.pi * 1000.0 * t)
    side_mid = 0.02 * np.sin(2.0 * math.pi * 1020.0 * t)
    sub_l = 0.10 * np.sin(2.0 * math.pi * 60.0 * t)
    sub_r = -0.10 * np.sin(2.0 * math.pi * 60.0 * t)  # out-of-phase sub should be pulled mono

    # Case A: adaptive target-width stereo on narrow vs wide midrange:
    # - stereo_width_enabled=False leaves raw stereo completely untouched
    # - positive stereo_width_pct widens narrow midrange toward a wider target
    # - negative stereo_width_pct tightens wide midrange toward a narrower target
    narrow = np.stack([mid + side_mid, mid - side_mid], axis=1).astype(np.float32)
    wide_side = 0.11 * np.sin(2.0 * math.pi * 1020.0 * t)
    wide = np.stack([mid + wide_side, mid - wide_side], axis=1).astype(np.float32)

    cfg_w0 = BroadcastDspConfig.from_preset(
        "transparent", {"stereo_width_enabled": True, "stereo_width_pct": 0.0, "bass_mono_enabled": False}
    )
    cfg_w80 = BroadcastDspConfig.from_preset(
        "transparent",
        {
            "stereo_width_enabled": True,
            "stereo_width_pct": 80.0,
            "stereo_max_boost_db": 6.0,
            "bass_mono_enabled": False,
        },
    )
    cfg_w80_off = BroadcastDspConfig.from_preset(
        "transparent", {"stereo_width_enabled": False, "stereo_width_pct": 80.0, "bass_mono_enabled": False}
    )
    cfg_wm40 = BroadcastDspConfig.from_preset(
        "transparent",
        {
            "stereo_width_enabled": True,
            "stereo_width_pct": -40.0,
            "stereo_max_atten_db": 6.0,
            "bass_mono_enabled": False,
        },
    )
    s_raw_narrow = analyze_audio(narrow, sr).side_to_mid_db
    s_raw_wide = analyze_audio(wide, sr).side_to_mid_db
    with (
        BroadcastDspEngine(sr, cfg_w0) as e0,
        BroadcastDspEngine(sr, cfg_w80) as e80,
        BroadcastDspEngine(sr, cfg_w80_off) as e80_off,
        BroadcastDspEngine(sr, cfg_wm40) as em40,
    ):
        s0 = analyze_audio(e0.process_array(narrow), sr).side_to_mid_db
        s80 = analyze_audio(e80.process_array(narrow), sr).side_to_mid_db
        s80_off = analyze_audio(e80_off.process_array(narrow), sr).side_to_mid_db
        sm40_wide = analyze_audio(em40.process_array(wide), sr).side_to_mid_db
        m80 = e80.metrics()
        mm40 = em40.metrics()
    # Stereo width disabled bypasses adaptive imaging completely (matches raw input S/M)
    assert abs(s80_off - s_raw_narrow) < 0.1
    # Adaptive target-width imaging at 0% gently pulls narrow tracks toward balanced stereo;
    # +80% widens further; -40% tightens wide tracks cleanly
    assert s0 > s_raw_narrow + 1.5
    assert s80 > s0 + 1.5
    assert sm40_wide < s_raw_wide - 2.5
    # Band 4 (400-1.2kHz -> stereo_band_gain_db[1]) reports positive boost when widened, negative when tightened
    assert m80.stereo_band_gain_db[1] > 1.0
    assert mm40.stereo_band_gain_db[1] < -1.5

    # Case B: Multiband stereo trims act independently across zones (tighten low-mids, widen highs)
    low_mid_m = 0.08 * np.sin(2.0 * math.pi * 250.0 * t)
    low_mid_s = 0.07 * np.sin(2.0 * math.pi * 255.0 * t)  # very wide 250 Hz
    hi_m = 0.08 * np.sin(2.0 * math.pi * 6000.0 * t)
    hi_s = 0.015 * np.sin(2.0 * math.pi * 6030.0 * t)  # narrow 6 kHz
    mb_sig = np.stack([low_mid_m + low_mid_s + hi_m + hi_s, low_mid_m - low_mid_s + hi_m - hi_s], axis=1).astype(
        np.float32
    )
    cfg_mb = BroadcastDspConfig.from_preset(
        "transparent",
        {
            "stereo_width_enabled": True,
            "stereo_width_pct": 0.0,
            "stereo_band_trim_pct": [-30.0, 0.0, 0.0, 30.0],
            "stereo_max_boost_db": 6.0,
            "stereo_max_atten_db": 6.0,
            "bass_mono_enabled": False,
        },
    )
    with BroadcastDspEngine(sr, cfg_mb) as emb:
        _ = emb.process_array(mb_sig)
        mmb = emb.metrics()
    assert mmb.stereo_band_gain_db[0] < -0.8  # Band 3 (150-400 Hz) tightened
    assert mmb.stereo_band_gain_db[3] > 0.8   # Band 6 (3.5-9 kHz) widened

    # Case C: wide 60 Hz sub -> independent Mono Bass collapses side energy below cutoff even at width == 0%
    wide_sub = np.stack([sub_l, sub_r], axis=1).astype(np.float32)
    cfg_bm_off = BroadcastDspConfig.from_preset("transparent", {"stereo_width_pct": 0.0, "bass_mono_enabled": False})
    cfg_bm_on = BroadcastDspConfig.from_preset(
        "transparent", {"stereo_width_pct": 0.0, "bass_mono_enabled": True, "bass_mono_freq_hz": 150.0}
    )
    with BroadcastDspEngine(sr, cfg_bm_off) as e0, BroadcastDspEngine(sr, cfg_bm_on) as e1:
        out0 = e0.process_array(wide_sub)
        out1 = e1.process_array(wide_sub)
    side_rms_0 = float(np.sqrt(np.mean((0.5 * (out0[:, 0] - out0[:, 1])) ** 2)))
    side_rms_1 = float(np.sqrt(np.mean((0.5 * (out1[:, 0] - out1[:, 1])) ** 2)))
    assert side_rms_1 < side_rms_0 * 0.15


@pytest.mark.parametrize("pcm_fmt", ["f32le", "s16le", "s24le", "s32le"])
def test_pcm_bytes_roundtrip_all_formats(pcm_fmt: str) -> None:
    sr = 44100
    src = _make_music_like_stereo(sr, seconds=0.25)
    raw_in = encode_pcm(src, pcm_fmt)
    with BroadcastDspEngine(sr, BroadcastDspConfig.from_preset("modern_radio")) as eng:
        raw_out = eng.process_pcm_bytes(raw_in, pcm_format=pcm_fmt, channels=2)
    assert len(raw_out) == len(raw_in)
    decoded = decode_pcm(raw_out, pcm_fmt, channels=2)
    assert decoded.shape == src.shape
    assert np.all(np.isfinite(decoded))


def test_mono_input_processing() -> None:
    sr = 44100
    t = np.arange(sr // 2, dtype=np.float32) / sr
    mono = (0.2 * np.sin(2.0 * math.pi * 440.0 * t))[:, None]
    with BroadcastDspEngine(sr, BroadcastDspConfig.from_preset("modern_radio")) as eng:
        out = eng.process_array(mono)
    assert out.shape == mono.shape
    assert np.all(np.isfinite(out))


def test_agc_disable_holds_zero_agc_gain() -> None:
    sr = 44100
    t = np.arange(sr * 2, dtype=np.float64) / sr
    quiet = (0.03 * np.sin(2.0 * math.pi * 440.0 * t)).astype(np.float32)
    src = np.stack([quiet, quiet], axis=1)

    with BroadcastDspEngine(sr, BroadcastDspConfig.from_preset("modern_radio", {"agc_enabled": False})) as eng:
        _ = eng.process_array(src)
        assert abs(eng.metrics().agc_gain_db) < 0.05


def test_agc_max_range_db_caps_boost() -> None:
    sr = 44100
    t = np.arange(sr * 4, dtype=np.float64) / sr
    # -26 dBFS RMS: comfortably above slow-gate (-30 dBFS) so AGC tracks at full speed up to cap
    quiet = (0.07 * np.sin(2.0 * math.pi * 440.0 * t)).astype(np.float32)
    src = np.stack([quiet, quiet], axis=1)

    with BroadcastDspEngine(
        sr,
        BroadcastDspConfig.from_preset(
            "modern_radio",
            {"agc_enabled": True, "range_pct": 100.0, "agc_max_range_db": 3.0, "agc_speed_pct": 55.0},
        ),
    ) as eng:
        _ = eng.process_array(src)
        agc_db = eng.metrics().agc_gain_db
        assert 2.0 < agc_db <= 3.05


def test_dual_threshold_agc_slow_gate_and_freeze() -> None:
    sr = 44100
    t = np.arange(sr * 3, dtype=np.float64) / sr
    # -36 dBFS RMS lies between slow_gate (-30 dB) and freeze (-42 dB)
    mid_quiet = (0.022 * np.sin(2.0 * math.pi * 440.0 * t)).astype(np.float32)
    src_slow = np.stack([mid_quiet, mid_quiet], axis=1)
    # -52 dBFS RMS lies below freeze (-42 dB)
    very_quiet = (0.0035 * np.sin(2.0 * math.pi * 440.0 * t)).astype(np.float32)
    src_freeze = np.stack([very_quiet, very_quiet], axis=1)

    cfg = BroadcastDspConfig.from_preset(
        "studio_punch",
        {
            "agc_enabled": True,
            "agc_gate_slow_db": -30.0,
            "agc_freeze_db": -42.0,
            "agc_max_range_db": 8.0,
            "agc_speed_pct": 45.0,
        },
    )
    with BroadcastDspEngine(sr, cfg) as e_slow, BroadcastDspEngine(sr, cfg) as e_freeze:
        _ = e_slow.process_array(src_slow)
        _ = e_freeze.process_array(src_freeze)
        g_slow = e_slow.metrics().agc_gain_db
        g_freeze = e_freeze.metrics().agc_gain_db
    # Frozen signal barely moves; slow-gated signal climbs gently but does not surge to full 8 dB
    assert abs(g_freeze) < 0.25
    assert 0.3 < g_slow < 4.5


def test_c_abi_struct_size_and_default_preset_parity() -> None:
    import ctypes

    lib = load_native_library()
    assert lib.dsp_params_size() == ctypes.sizeof(_CDspParams)
    assert lib.dsp_metrics_size() == ctypes.sizeof(_CDspMetrics)
    assert DEFAULT_PRESET == "studio_punch"
    cfg = BroadcastDspConfig()
    assert cfg.preset == "studio_punch"
    assert cfg.bass_mono_enabled is True
    assert cfg.bass_mono_freq_hz == pytest.approx(140.0)


def test_pro_core_v2_glue_and_hf_limiter() -> None:
    sr = 44100
    # Drive with normal-level (-14 dBFS) music-like signal ending near a beat crest so WB2 engages cleanly
    src = (_make_music_like_stereo(sr, seconds=2.08) * 2.2).astype(np.float32)
    with BroadcastDspEngine(sr, BroadcastDspConfig.from_preset("studio_punch")) as eng:
        _ = eng.process_array(src)
        m = eng.metrics()
    # Both WB1 (pre-multiband) and WB2 (post-multiband) glue stages engage smoothly on full-level music
    assert m.wb1_gr_db < -0.5
    assert m.glue_gr_db < -0.25

    # HF de-esser / brilliance limiter should tame strong 8 kHz energy when hf_limit_db > 0
    t = np.arange(sr * 2, dtype=np.float64) / sr
    sibilant = (0.35 * np.sin(2.0 * math.pi * 8000.0 * t)).astype(np.float32)
    sib_stereo = np.stack([sibilant, sibilant], axis=1)
    cfg_no_hf = BroadcastDspConfig.from_preset("transparent", {"hf_limit_db": 0.0, "final_drive_db": 0.0})
    cfg_hf = BroadcastDspConfig.from_preset("transparent", {"hf_limit_db": 8.0, "final_drive_db": 0.0})
    with BroadcastDspEngine(sr, cfg_no_hf) as e0, BroadcastDspEngine(sr, cfg_hf) as e1:
        rms0 = float(np.sqrt(np.mean(e0.process_array(sib_stereo)[sr // 2 :] ** 2)))
        rms1 = float(np.sqrt(np.mean(e1.process_array(sib_stereo)[sr // 2 :] ** 2)))
    assert rms1 < rms0 * 0.78


def test_pro_core_v3_split_band_imd_and_wb1_and_transient_restorer() -> None:
    sr = 48000
    t = np.arange(sr * 5, dtype=np.float64) / sr
    # Standard 4:1 two-tone IMD test: 60 Hz + 7 kHz (-6 dBFS peak) driven at +6 dB & 100% clip balance
    sig = (0.40095 * np.sin(2.0 * math.pi * 60.0 * t) + 0.10024 * np.sin(2.0 * math.pi * 7000.0 * t)).astype(
        np.float32
    )
    stereo = np.stack([sig, sig], axis=1)
    cfg = BroadcastDspConfig.from_preset(
        "studio_punch", {"final_drive_db": 6.0, "clip_vs_limit_pct": 100.0}
    )
    with BroadcastDspEngine(sr, cfg) as eng:
        out = eng.process_array(stereo)
        m = eng.metrics()

    seg = out[-sr * 2 :, 0].astype(np.float64)
    freqs = np.fft.rfftfreq(len(seg), 1.0 / sr)
    spec = np.abs(np.fft.rfft(seg)) ** 2
    p7 = spec[int(np.argmin(np.abs(freqs - 7000.0)))]
    sidebands = sum(
        spec[int(np.argmin(np.abs(freqs - (7000.0 - df))))]
        + spec[int(np.argmin(np.abs(freqs - (7000.0 + df))))]
        for df in (60.0, 120.0, 180.0, 240.0)
    )
    imd_db = 10.0 * math.log10(max(sidebands / max(p7, 1e-24), 1e-20))
    assert imd_db < -70.0, f"Expected split-band two-tone IMD < -70 dB at +6 dB/100% clip, got {imd_db:.1f} dB"
    assert m.output_true_peak_dbtp <= cfg.output_ceiling_dbtp + 0.1

    # Verify WB1, 2-band AGC, and Dynamic Transient Restorer metrics populate cleanly on pulsed music
    src = (_make_music_like_stereo(sr, seconds=3.0) * 2.4).astype(np.float32)
    cfg_v3 = BroadcastDspConfig.from_preset(
        "studio_punch",
        {"transient_restore_pct": 75.0, "wb1_density_pct": 75.0, "agc_bass_coupling_pct": 40.0},
    )
    with BroadcastDspEngine(sr, cfg_v3) as eng:
        _ = eng.process_array(src)
        m3 = eng.metrics()
    assert m3.transient_boost_db > 0.2
    assert m3.wb1_gr_db < -0.2
    assert math.isfinite(m3.agc_bass_gain_db)


def test_metering_report_formatting() -> None:
    sr = 44100
    src = _make_music_like_stereo(sr, seconds=2.0)
    with BroadcastDspEngine(sr, BroadcastDspConfig.from_preset("modern_radio")) as eng:
        out = eng.process_array(src)
    report = format_comparison_report(
        analyze_audio(src, sr),
        analyze_audio(out, sr),
        preset_name="Modern Radio (Dense)",
    )
    assert "Integrated Loudness (LUFS)" in report
    assert "True Peak 4x (dBTP)" in report
    assert "Band 7" in report

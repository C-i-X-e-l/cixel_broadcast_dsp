"""Tests for on-disk /data/broadcast_dsp_presets/ store and JSON import/export."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from cixel_broadcast_dsp.config import DEFAULT_PRESET, PRESETS, BroadcastDspConfig
from cixel_broadcast_dsp.presets import (
    PRESET_CURRENT,
    delete_preset_file,
    ensure_default_presets,
    export_preset_json,
    list_presets,
    load_preset_by_slug,
    parse_preset_json,
    save_current_preset,
    save_preset_file,
)


def test_populate_and_list_presets_alphabetical(tmp_path: Path) -> None:
    pdir = tmp_path / "broadcast_dsp_presets"
    ensure_default_presets(pdir)
    files = sorted(p.name for p in pdir.glob("*.json"))
    assert len(files) == len(PRESETS)

    listed = list_presets(pdir)
    titles = [title for _, title in listed]
    assert titles == sorted(titles, key=str.lower)
    assert DEFAULT_PRESET == "studio_punch"
    assert any(slug == DEFAULT_PRESET for slug, _ in listed)


def test_ensure_defaults_never_overwrites_user_edits(tmp_path: Path) -> None:
    pdir = tmp_path / "presets"
    ensure_default_presets(pdir)
    mr = pdir / "modern_radio.json"
    raw = json.loads(mr.read_text(encoding="utf-8"))
    raw["final_drive_db"] = 4.2
    mr.write_text(json.dumps(raw, indent=2), encoding="utf-8")

    ensure_default_presets(pdir)
    loaded = load_preset_by_slug("modern_radio", pdir)
    assert loaded is not None
    assert loaded.final_drive_db == pytest.approx(4.2)


def test_save_current_and_named_preset_and_delete(tmp_path: Path) -> None:
    pdir = tmp_path / "presets"
    ensure_default_presets(pdir)

    cfg = BroadcastDspConfig.from_preset("modern_radio", {"final_drive_db": 3.3, "bass_boost_db": 4.0})
    cur_path = save_current_preset(cfg, pdir)
    assert cur_path is not None and cur_path.name == "current.json"
    assert load_preset_by_slug(PRESET_CURRENT, pdir).final_drive_db == pytest.approx(3.3)

    slug, saved_path = save_preset_file(cfg, "My Radio Night", pdir)
    assert slug == "my_radio_night"
    assert saved_path.is_file()

    # Protected presets cannot be deleted
    with pytest.raises(ValueError):
        delete_preset_file(DEFAULT_PRESET, pdir)
    with pytest.raises(ValueError):
        delete_preset_file(PRESET_CURRENT, pdir)

    deleted = delete_preset_file(slug, pdir)
    assert deleted == saved_path
    assert not saved_path.exists()

    # Deleting a built-in preset must not cause ensure_default_presets to resurrect it
    delete_preset_file("warm_lounge", pdir)
    ensure_default_presets(pdir)
    assert not (pdir / "warm_lounge.json").exists()


def test_export_and_import_json_roundtrip() -> None:
    orig = BroadcastDspConfig.from_preset(
        "classic_fm",
        {
            "final_drive_db": 1.8,
            "bass_shape_pct": 68.0,
            "glue_density_pct": 52.0,
            "stereo_band_trim_pct": [-16.0, -10.0, 2.0, 8.0],
            "band_trim_db": [1.0, 0.5, -0.5, 0.0, 1.2, 0.8, 0.9],
            "band_attack_scale": [1.1, 1.0, 0.9, 1.0, 1.0, 0.85, 0.8],
            "band_release_scale": [1.2, 1.0, 1.0, 0.95, 0.9, 0.85, 0.8],
            "band_thresh_offset_db": [0.5, 0.0, -0.5, 0.0, 0.5, 0.0, -0.5],
            "band_lim_offset_db": [0.0, 0.5, 0.0, 0.0, -0.5, -1.0, -1.0],
        },
    )
    payload = export_preset_json(orig, display_name="Custom Evening FM")
    name, parsed = parse_preset_json(payload)
    assert name == "Custom Evening FM"
    assert parsed.final_drive_db == pytest.approx(1.8)
    assert parsed.bass_shape_pct == pytest.approx(68.0)
    assert parsed.glue_density_pct == pytest.approx(52.0)
    assert parsed.stereo_band_trim_pct == pytest.approx([-16.0, -10.0, 2.0, 8.0])
    assert parsed.band_trim_db == pytest.approx([1.0, 0.5, -0.5, 0.0, 1.2, 0.8, 0.9])
    assert parsed.band_attack_scale == pytest.approx([1.1, 1.0, 0.9, 1.0, 1.0, 0.85, 0.8])
    assert parsed.band_release_scale == pytest.approx([1.2, 1.0, 1.0, 0.95, 0.9, 0.85, 0.8])
    assert parsed.band_thresh_offset_db == pytest.approx([0.5, 0.0, -0.5, 0.0, 0.5, 0.0, -0.5])
    assert parsed.band_lim_offset_db == pytest.approx([0.0, 0.5, 0.0, 0.0, -0.5, -1.0, -1.0])


def test_legacy_v1_preset_json_migrates_cleanly() -> None:
    legacy_payload = json.dumps(
        {
            "name": "Legacy Radio",
            "preset": "modern_radio",
            "final_drive_db": 2.2,
            "bass_boost_db": 4.0,
            "agc_gate_db": -44.0,
        }
    )
    name, parsed = parse_preset_json(legacy_payload)
    assert name == "Legacy Radio"
    assert parsed.final_drive_db == pytest.approx(2.2)
    assert parsed.deep_bass_db == pytest.approx(4.0)
    assert parsed.mid_bass_db == pytest.approx(2.6)
    assert parsed.agc_freeze_db == pytest.approx(-44.0)
    assert parsed.agc_gate_slow_db > parsed.agc_freeze_db

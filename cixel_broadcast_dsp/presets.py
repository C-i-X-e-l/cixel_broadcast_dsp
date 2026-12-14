"""On-disk /data/broadcast_dsp_presets/ store and JSON import/export."""

from __future__ import annotations

import json
import logging
import os
import re
from dataclasses import fields
from pathlib import Path
from typing import Any

from .config import DEFAULT_PRESET, PRESETS, BroadcastDspConfig

LOGGER = logging.getLogger(__name__)

DEFAULT_PRESETS_DIR = "/data/broadcast_dsp_presets"
ENV_PRESETS_DIR = "CIXEL_BROADCAST_PRESETS_DIR"
PRESET_CURRENT = "current"
CURRENT_PRESET_TITLE = "Current"

PRESET_TITLES: dict[str, str] = {
    "modern_radio": "Modern Radio (Dense)",
    "studio_punch": "Studio Punch (Focused)",
    "classic_fm": "Classic FM (Balanced)",
    "punchy_chr": "Punchy CHR / High Energy",
    "warm_lounge": "Warm Lounge / Smooth",
    "transparent": "Transparent Leveler",
    "late_night": "Late Night (Low Volume)",
}


def get_presets_dir(explicit_dir: str | Path | None = None) -> Path:
    if explicit_dir is not None:
        return Path(explicit_dir)
    return Path(os.environ.get(ENV_PRESETS_DIR, DEFAULT_PRESETS_DIR))


def slugify_preset_name(name: str) -> str:
    slug = re.sub(r"[^a-z0-9]+", "_", name.strip().lower()).strip("_")
    if not slug or slug in ("custom", PRESET_CURRENT):
        slug = "user_preset"
    return slug[:48]


def ensure_default_presets(presets_dir: str | Path | None = None) -> Path | None:
    """Populate built-in JSON presets into ``presets_dir`` once per preset slug (respecting deletions)."""
    target = get_presets_dir(presets_dir)
    try:
        if not target.exists():
            if not target.parent.exists() or not os.access(target.parent, os.W_OK):
                return None
            target.mkdir(parents=True, exist_ok=True)

        if not os.access(target, os.W_OK):
            return None

        marker_path = target / ".seeded_presets"
        already_seeded: set[str] = set()
        if marker_path.is_file():
            try:
                already_seeded = {
                    line.strip()
                    for line in marker_path.read_text(encoding="utf-8").splitlines()
                    if line.strip()
                }
            except OSError:
                pass
        elif any(target.glob("*.json")):
            # Existing directory created before marker tracking: mark currently present JSON stems as seeded
            already_seeded = {p.stem.strip().lower() for p in target.glob("*.json")}

        added: list[str] = []
        for slug in PRESETS:
            if slug in already_seeded:
                continue
            path = target / f"{slug}.json"
            if not path.exists():
                cfg = BroadcastDspConfig.from_preset(slug)
                payload = {
                    "name": PRESET_TITLES.get(slug, slug.replace("_", " ").title()),
                    **cfg.to_dict(),
                }
                payload["preset"] = slug
                path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
                added.append(slug)
            already_seeded.add(slug)

        if added or not marker_path.exists():
            marker_path.write_text("\n".join(sorted(already_seeded)) + "\n", encoding="utf-8")
            if added:
                LOGGER.info("Populated %d built-in broadcast DSP preset(s) in %s: %s", len(added), target, ", ".join(added))
        return target
    except OSError as err:
        LOGGER.debug("Could not populate broadcast presets dir %s: %s", target, err)
        return None


def parse_preset_json(
    text: str, fallback_name: str = "Imported Preset"
) -> tuple[str, BroadcastDspConfig]:
    """Parse a JSON preset string into ``(display_name, BroadcastDspConfig)``."""
    cleaned = text.strip()
    if not cleaned:
        raise ValueError("Preset data is empty")
    raw = json.loads(cleaned)
    if not isinstance(raw, dict):
        raise ValueError("JSON preset must be an object")

    display_name = str(raw.get("name") or raw.get("preset") or fallback_name).strip()
    slug = slugify_preset_name(display_name)
    valid_fields = {f.name for f in fields(BroadcastDspConfig)} | {"bass_boost_db", "agc_gate_db"}
    overrides: dict[str, Any] = {k: v for k, v in raw.items() if k in valid_fields}
    base_preset = str(raw.get("preset", DEFAULT_PRESET)).strip().lower()
    if base_preset not in PRESETS:
        base_preset = DEFAULT_PRESET
    cfg = BroadcastDspConfig.from_preset(base_preset, overrides)
    cfg.preset = slug
    return display_name, cfg


def export_preset_json(cfg: BroadcastDspConfig, display_name: str | None = None) -> str:
    """Serialize a BroadcastDspConfig into a compact, shareable JSON string."""
    payload: dict[str, Any] = {
        "name": display_name or PRESET_TITLES.get(cfg.preset, cfg.preset.replace("_", " ").title()),
        **cfg.to_dict(),
    }
    return json.dumps(payload, separators=(",", ":"))


def save_preset_file(
    cfg: BroadcastDspConfig,
    display_name: str,
    presets_dir: str | Path | None = None,
) -> tuple[str, Path]:
    """Save a named preset to ``<presets_dir>/<slug>.json``."""
    target = get_presets_dir(presets_dir)
    target.mkdir(parents=True, exist_ok=True)
    slug = slugify_preset_name(display_name)
    cfg_copy = BroadcastDspConfig.from_preset(DEFAULT_PRESET, {**cfg.to_dict(), "preset": slug})
    cfg_copy.preset = slug
    payload = {"name": display_name.strip() or slug, **cfg_copy.to_dict()}
    out_path = target / f"{slug}.json"
    out_path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    return slug, out_path


def save_current_preset(
    cfg: BroadcastDspConfig,
    presets_dir: str | Path | None = None,
) -> Path | None:
    """Pseudo-save live tweaked slider settings into ``<presets_dir>/current.json``."""
    target = get_presets_dir(presets_dir)
    try:
        target.mkdir(parents=True, exist_ok=True)
        cfg_copy = BroadcastDspConfig.from_preset(
            DEFAULT_PRESET, {**cfg.to_dict(), "preset": PRESET_CURRENT}
        )
        cfg_copy.preset = PRESET_CURRENT
        payload = {"name": CURRENT_PRESET_TITLE, **cfg_copy.to_dict()}
        out_path = target / f"{PRESET_CURRENT}.json"
        out_path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
        return out_path
    except OSError as err:
        LOGGER.debug("Could not write current broadcast preset to %s: %s", target, err)
        return None


def delete_preset_file(slug: str, presets_dir: str | Path | None = None) -> Path:
    """Delete a preset file by slug (protects ``modern_radio`` default and ``current``)."""
    key = slug.strip().lower()
    if key in ("", "custom", PRESET_CURRENT):
        raise ValueError(
            "Cannot delete the active 'Current' working preset; select a saved preset to delete."
        )
    if key == DEFAULT_PRESET:
        raise ValueError(f"Cannot delete the default '{PRESET_TITLES[DEFAULT_PRESET]}' preset.")

    target = get_presets_dir(presets_dir)
    if not target.is_dir():
        raise FileNotFoundError(f"Presets directory not found: {target}")
    json_path = target / f"{key}.json"
    if json_path.is_file():
        json_path.unlink()
        return json_path
    raise FileNotFoundError(f"Preset '{key}' does not exist in {target}")


def list_presets(presets_dir: str | Path | None = None) -> list[tuple[str, str]]:
    """Return alphabetically ordered ``[(slug, display_title), ...]`` of available presets."""
    ensure_default_presets(presets_dir)
    target = get_presets_dir(presets_dir)

    if not target.is_dir():
        return sorted(
            [(slug, PRESET_TITLES.get(slug, slug.replace("_", " ").title())) for slug in PRESETS],
            key=lambda item: (item[1].lower(), item[0]),
        )

    disk_found: dict[str, str] = {}
    for fpath in sorted(target.glob("*.json"), key=lambda p: p.stem.lower()):
        raw_stem = fpath.stem.strip().lower()
        slug = PRESET_CURRENT if raw_stem == PRESET_CURRENT else slugify_preset_name(fpath.stem)
        try:
            raw = json.loads(fpath.read_text(encoding="utf-8"))
            title = (
                CURRENT_PRESET_TITLE
                if slug == PRESET_CURRENT
                else str(raw.get("name") or fpath.stem.replace("_", " ").title())
            )
        except Exception:
            continue
        disk_found[slug] = title

    if not disk_found:
        return sorted(
            [(slug, PRESET_TITLES.get(slug, slug.replace("_", " ").title())) for slug in PRESETS],
            key=lambda item: (item[1].lower(), item[0]),
        )

    if DEFAULT_PRESET not in disk_found:
        disk_found[DEFAULT_PRESET] = PRESET_TITLES[DEFAULT_PRESET]

    return sorted(disk_found.items(), key=lambda item: (item[1].lower(), item[0]))


def load_preset_by_slug(
    slug: str, presets_dir: str | Path | None = None
) -> BroadcastDspConfig | None:
    """Load a preset from disk first (preserving user edits), falling back to built-ins."""
    ensure_default_presets(presets_dir)
    key = slug.strip().lower()
    target = get_presets_dir(presets_dir)

    if target.is_dir():
        json_path = target / f"{key}.json"
        if json_path.is_file():
            try:
                _, cfg = parse_preset_json(json_path.read_text(encoding="utf-8"), fallback_name=key)
                cfg.preset = key
                return cfg
            except Exception as err:
                LOGGER.warning("Failed to load broadcast preset %s: %s", json_path, err)

    if key in PRESETS:
        return BroadcastDspConfig.from_preset(key)
    return None

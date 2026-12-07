"""Persistent JSON configuration management."""
from __future__ import annotations

import json
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

from abid_kyc_studio.core.constants import get_app_data_dir, get_documents_dir


@dataclass
class AppConfig:
    """Strongly typed application settings."""

    custom_adb_path: str = ""
    custom_ldplayer_path: str = ""
    default_export_dir: str = field(default_factory=lambda: str(get_documents_dir() / "Exports"))
    default_export_format: str = "PNG"
    jpeg_export_quality: int = 95
    min_recommended_width: int = 800
    min_recommended_height: int = 600
    blur_threshold: float = 90.0
    auto_check_dependencies_on_startup: bool = True
    redact_sensitive_paths_in_reports: bool = True
    last_adb_endpoint: str = ""
    bootstrap_completed: bool = False
    force_offline_mode: bool = False
    low_ram_mode: bool = True
    max_inference_threads: int = 2


class ConfigManager:
    """Load, validate, and persist application configuration safely."""

    def __init__(self, config_path: Path | None = None) -> None:
        self.config_path = config_path or (get_app_data_dir() / "config.json")
        self.config = self.load()

    def load(self) -> AppConfig:
        """Load config from disk, falling back to defaults on missing or invalid JSON."""
        defaults = AppConfig()
        if not self.config_path.exists():
            return defaults
        try:
            raw: dict[str, Any] = json.loads(self.config_path.read_text(encoding="utf-8"))
            if not isinstance(raw, dict):
                return defaults
            valid_fields = asdict(defaults)
            for key, default_val in valid_fields.items():
                if key in raw and isinstance(raw[key], type(default_val)):
                    valid_fields[key] = raw[key]
            return AppConfig(**valid_fields)
        except (OSError, json.JSONDecodeError, TypeError, ValueError):
            return defaults

    def save(self) -> Path:
        """Write current configuration atomically to disk."""
        self.config_path.parent.mkdir(parents=True, exist_ok=True)
        payload = json.dumps(asdict(self.config), indent=2)
        tmp_path = self.config_path.with_suffix(".tmp")
        tmp_path.write_text(payload, encoding="utf-8")
        tmp_path.replace(self.config_path)
        return self.config_path

    def reset_defaults(self) -> AppConfig:
        """Restore default settings and persist."""
        self.config = AppConfig()
        self.save()
        return self.config

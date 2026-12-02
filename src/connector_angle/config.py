"""Application configuration loaded from TOML and environment variables."""

import os
import tomllib
from dataclasses import dataclass
from pathlib import Path
from typing import Any

DEFAULT_ENVIRONMENT = "development"
DEFAULT_LOG_LEVEL = "INFO"
CONFIG_PATH = Path("config/config.toml")
LOG_LEVELS = ("DEBUG", "PERF", "INFO", "WARNING", "ERROR", "CRITICAL")


@dataclass(frozen=True, slots=True)
class OrientationSettings:
    """Orientation estimation inputs, outputs and polar sampling geometry."""

    input_dir: Path = Path("data/input")
    output_dir: Path = Path("data/output")
    band_inner_ratio: float = 0.1
    band_outer_ratio: float = 0.8
    center_search_px: float = 6.0

    @classmethod
    def from_table(cls, table: dict[str, Any]) -> "OrientationSettings":
        """Build settings from the [orientation] TOML table and validate ranges."""
        defaults = cls()
        settings = cls(
            input_dir=Path(table.get("input_dir", defaults.input_dir)),
            output_dir=Path(table.get("output_dir", defaults.output_dir)),
            band_inner_ratio=float(table.get("band_inner_ratio", defaults.band_inner_ratio)),
            band_outer_ratio=float(table.get("band_outer_ratio", defaults.band_outer_ratio)),
            center_search_px=float(table.get("center_search_px", defaults.center_search_px)),
        )
        if not 0.0 <= settings.band_inner_ratio < settings.band_outer_ratio <= 1.0:
            raise ValueError("orientation band must satisfy 0 <= inner < outer <= 1")
        if settings.center_search_px < 0.0:
            raise ValueError("orientation.center_search_px must be non-negative")
        return settings


@dataclass(frozen=True, slots=True)
class Settings:
    """Runtime settings."""

    environment: str = DEFAULT_ENVIRONMENT
    log_level: str = DEFAULT_LOG_LEVEL
    orientation: OrientationSettings = OrientationSettings()

    @classmethod
    def from_env(cls) -> "Settings":
        """Load TOML settings with environment variable overrides."""
        config_table: dict[str, Any] = {}
        if CONFIG_PATH.exists():
            with CONFIG_PATH.open("rb") as config_file:
                config_table = tomllib.load(config_file)
        configured_level = config_table.get("logging", {}).get("level", DEFAULT_LOG_LEVEL)
        log_level = os.getenv("LOG_LEVEL", configured_level)
        if not isinstance(log_level, str) or log_level.upper() not in LOG_LEVELS:
            raise ValueError(f"logging.level must be one of {', '.join(LOG_LEVELS)}")
        return cls(
            environment=os.getenv("APP_ENV", DEFAULT_ENVIRONMENT),
            log_level=log_level.upper(),
            orientation=OrientationSettings.from_table(config_table.get("orientation", {})),
        )

"""Application settings loaded from environment / .env without leaking credentials."""

from pathlib import Path
from typing import Literal, Optional
from pydantic import Field, SecretStr
from pydantic_settings import BaseSettings, SettingsConfigDict


DEFAULT_SERVICE_ROOT = Path(__file__).resolve().parents[2]


class AppSettings(BaseSettings):
    """Runtime settings sourced strictly from environment variables / .env."""

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )

    service_root: Path = Field(default=DEFAULT_SERVICE_ROOT)
    rules_dir: Path = Field(default=DEFAULT_SERVICE_ROOT / "config" / "rules")
    data_provider: Literal["replay", "groww"] = Field(default="replay")
    replay_data_dir: Path = Field(
        default=DEFAULT_SERVICE_ROOT / "tests" / "fixtures" / "synthetic_replay"
    )

    database_url: str = Field(
        default=f"sqlite:///{(DEFAULT_SERVICE_ROOT / 'data' / 'nifty_fno.db').as_posix()}"
    )
    timescale_database_url: Optional[SecretStr] = Field(default=None)

    # Read-only broker credentials (never printed, logged, or committed)
    groww_api_key: Optional[SecretStr] = Field(default=None)
    groww_api_secret: Optional[SecretStr] = Field(default=None)
    groww_access_token: Optional[SecretStr] = Field(default=None)
    groww_api_base_url: str = Field(default="https://api.groww.in/v1")
    groww_instrument_csv_url: str = Field(
        default="https://growwapi-assets.groww.in/instruments/instrument.csv"
    )
    groww_max_req_per_min: int = Field(default=240, ge=1, le=300)

    twelve_data_api_key: Optional[SecretStr] = Field(default=None)

    def safe_summary(self) -> dict[str, object]:
        """Return non-sensitive diagnostic summary (credentials masked)."""
        return {
            "data_provider": self.data_provider,
            "rules_dir": str(self.rules_dir),
            "replay_data_dir": str(self.replay_data_dir),
            "database_backend": "sqlite" if self.database_url.startswith("sqlite") else "postgresql",
            "groww_configured": bool(
                (self.groww_access_token and self.groww_access_token.get_secret_value())
                or (self.groww_api_key and self.groww_api_key.get_secret_value())
            ),
        }


def get_settings() -> AppSettings:
    """Create a fresh settings instance."""
    return AppSettings()

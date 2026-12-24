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
    data_provider: Literal["replay", "demo", "groww", "upstox", "dhanhq", "kite", "licensed_nse"] = Field(
        default="replay"
    )
    demo_mode: bool = Field(default=False)
    replay_data_dir: Path = Field(
        default=DEFAULT_SERVICE_ROOT / "tests" / "fixtures" / "synthetic_replay"
    )
    parquet_data_dir: Path = Field(default=DEFAULT_SERVICE_ROOT / "data" / "parquet")
    prediction_log_db_path: Path = Field(default=DEFAULT_SERVICE_ROOT / "data" / "prediction_log.db")
    live_oos_rolling_window_days: int = Field(default=90, ge=1)
    live_oos_max_staleness_hours: float = Field(default=72.0, gt=0.0)
    live_oos_min_samples: int = Field(default=250, ge=250)
    live_oos_min_eff_samples: int = Field(default=100, ge=1)
    model_artifacts_dir: Path = Field(default=DEFAULT_SERVICE_ROOT / "data" / "models")
    mlflow_tracking_uri: str = Field(
        default=f"sqlite:///{(DEFAULT_SERVICE_ROOT / 'data' / 'mlflow.db').as_posix()}"
    )

    database_url: str = Field(
        default=f"sqlite:///{(DEFAULT_SERVICE_ROOT / 'data' / 'nifty_fno.db').as_posix()}"
    )
    timescale_database_url: Optional[SecretStr] = Field(default=None)
    redis_url: Optional[str] = Field(default=None)

    # Read-only broker & data-feed credentials (never printed, logged, or committed)
    groww_api_key: Optional[SecretStr] = Field(default=None)
    groww_api_secret: Optional[SecretStr] = Field(default=None)
    groww_access_token: Optional[SecretStr] = Field(default=None)
    groww_api_base_url: str = Field(default="https://api.groww.in/v1")
    groww_instrument_csv_url: str = Field(
        default="https://growwapi-assets.groww.in/instruments/instrument.csv"
    )
    groww_max_req_per_min: int = Field(default=240, ge=1, le=300)

    upstox_api_key: Optional[SecretStr] = Field(default=None)
    upstox_api_secret: Optional[SecretStr] = Field(default=None)
    upstox_access_token: Optional[SecretStr] = Field(default=None)
    upstox_api_base_url: str = Field(default="https://api.upstox.com/v2")

    dhan_client_id: Optional[SecretStr] = Field(default=None)
    dhan_access_token: Optional[SecretStr] = Field(default=None)
    dhan_api_base_url: str = Field(default="https://api.dhan.co/v2")
    dhan_chain_min_interval_sec: float = Field(default=3.0, ge=3.0)

    kite_api_key: Optional[SecretStr] = Field(default=None)
    kite_access_token: Optional[SecretStr] = Field(default=None)
    kite_api_base_url: str = Field(default="https://api.kite.trade")

    nse_licensed_feed_url: Optional[str] = Field(default=None)
    nse_licensed_api_key: Optional[SecretStr] = Field(default=None)

    twelve_data_api_key: Optional[SecretStr] = Field(default=None)
    huggingface_finbert_model: str = Field(default="ProsusAI/finbert")
    gemini_api_key: Optional[SecretStr] = Field(default=None)
    gemini_model: str = Field(default="gemini-2.5-flash")

    # Offline local LLM rewriter (Ollama). Disabled by default; deterministic text is always the fallback.
    local_llm_enabled: bool = Field(default=False)
    local_llm_url: str = Field(default="http://127.0.0.1:11434")
    local_llm_model: str = Field(default="qwen3.5:4b")
    local_llm_fallback_model: str = Field(default="qwen3.5:2b")
    local_llm_timeout_sec: float = Field(default=10.0, gt=0.0, le=60.0)
    local_llm_keep_alive: str = Field(default="10m")

    # Local-only paper-trade view (never enabled on Vercel; zero order execution).
    trade_view_enabled: bool = Field(default=False)
    trade_view_log_db_path: Path = Field(default=DEFAULT_SERVICE_ROOT / "data" / "trade_view_log.db")

    def resolved_prediction_log_db_path(self) -> Path:
        """Return the single canonical absolute path to the append-only prediction log SQLite DB."""
        return Path(self.prediction_log_db_path).expanduser().resolve()

    def safe_summary(self) -> dict[str, object]:
        """Return non-sensitive diagnostic summary (credentials strictly masked)."""
        return {
            "data_provider": self.data_provider,
            "demo_mode": self.demo_mode,
            "rules_dir": str(self.rules_dir),
            "parquet_data_dir": str(self.parquet_data_dir),
            "prediction_log_db_path": str(self.resolved_prediction_log_db_path()),
            "live_oos_policy": {
                "rolling_window_days": self.live_oos_rolling_window_days,
                "max_staleness_hours": self.live_oos_max_staleness_hours,
                "min_samples": self.live_oos_min_samples,
                "min_eff_samples": self.live_oos_min_eff_samples,
            },
            "database_backend": "sqlite" if self.database_url.startswith("sqlite") else "postgresql",
            "redis_configured": bool(self.redis_url),
            "local_llm": {
                "enabled": self.local_llm_enabled,
                "model": self.local_llm_model,
                "fallback_model": self.local_llm_fallback_model,
                "timeout_sec": self.local_llm_timeout_sec,
            },
            "trade_view_enabled": self.trade_view_enabled,
            "providers_configured": {
                "groww": bool(
                    (self.groww_access_token and self.groww_access_token.get_secret_value())
                    or (self.groww_api_key and self.groww_api_key.get_secret_value())
                ),
                "upstox": bool(self.upstox_access_token and self.upstox_access_token.get_secret_value()),
                "dhanhq": bool(
                    self.dhan_client_id
                    and self.dhan_client_id.get_secret_value()
                    and self.dhan_access_token
                    and self.dhan_access_token.get_secret_value()
                ),
                "kite": bool(
                    self.kite_api_key
                    and self.kite_api_key.get_secret_value()
                    and self.kite_access_token
                    and self.kite_access_token.get_secret_value()
                ),
                "licensed_nse": bool(
                    self.nse_licensed_feed_url
                    and self.nse_licensed_api_key
                    and self.nse_licensed_api_key.get_secret_value()
                ),
            },
        }


def get_settings() -> AppSettings:
    """Create a fresh settings instance."""
    return AppSettings()

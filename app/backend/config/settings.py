from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path

from dotenv import load_dotenv


@dataclass(frozen=True)
class Settings:
    root_dir: Path
    model_bundle_path: Path
    temp_dir: Path

    nim_base_url: str
    nim_predict_path: str
    nim_status_path_template: str
    nim_api_key: str
    nim_timeout_sec: int
    nim_poll_interval_sec: float
    nim_max_poll_attempts: int
    allow_mock_nim: bool


def _to_bool(value: str, default: bool) -> bool:
    if value is None:
        return default
    return value.strip().lower() in {"1", "true", "yes", "y", "on"}


def get_settings() -> Settings:
    root_dir = Path(__file__).resolve().parents[3]
    backend_dir = root_dir / "app" / "backend"

    load_dotenv(backend_dir / ".env")

    model_bundle_default = root_dir / "outputs" / "model_artifacts" / "affinity_models_bundle.pkl"
    temp_dir_default = root_dir / "app" / "backend" / "storage" / "temp"

    return Settings(
        root_dir=root_dir,
        model_bundle_path=Path(os.getenv("MTP2_MODEL_BUNDLE_PATH", str(model_bundle_default))),
        temp_dir=Path(os.getenv("MTP2_TEMP_DIR", str(temp_dir_default))),
        nim_base_url=os.getenv("NIM_BASE_URL", "https://health.api.nvidia.com").strip(),
        nim_predict_path=os.getenv("NIM_PREDICT_PATH", "/v1/biology/openfold/openfold3/predict").strip(),
        nim_status_path_template=os.getenv("NIM_STATUS_PATH_TEMPLATE", "/v2/nvcf/pexec/status/{job_id}").strip(),
        nim_api_key=(os.getenv("NIM_API_KEY") or os.getenv("NVIDIA_API_KEY") or "").strip(),
        nim_timeout_sec=int(os.getenv("NIM_TIMEOUT_SEC", "120")),
        nim_poll_interval_sec=float(os.getenv("NIM_POLL_INTERVAL_SEC", "4")),
        nim_max_poll_attempts=int(os.getenv("NIM_MAX_POLL_ATTEMPTS", "45")),
        allow_mock_nim=_to_bool(os.getenv("ALLOW_MOCK_NIM"), default=True),
    )

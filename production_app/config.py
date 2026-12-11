"""Application settings loaded from environment variables."""

import os
from dataclasses import dataclass
from pathlib import Path

from dotenv import load_dotenv

load_dotenv()

BASE_DIR = Path(__file__).resolve().parent.parent


@dataclass(frozen=True)
class Settings:
    model_path: Path
    log_level: str
    environment: str
    test_size: float
    random_seed: int


def get_settings() -> Settings:
    return Settings(
        model_path=BASE_DIR / os.getenv("MODEL_PATH", "models/model.joblib"),
        log_level=os.getenv("LOG_LEVEL", "INFO").upper(),
        environment=os.getenv("ENVIRONMENT", "development"),
        test_size=float(os.getenv("TEST_SIZE", "0.2")),
        random_seed=int(os.getenv("RANDOM_SEED", "42")),
    )

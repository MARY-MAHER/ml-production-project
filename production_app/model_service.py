"""Save / load the fitted pipeline and run predictions."""

from pathlib import Path

import joblib
import pandas as pd
from sklearn.pipeline import Pipeline

from production_app.logging_config import get_logger

logger = get_logger(__name__)


class ModelNotFoundError(Exception):
    """Raised when the saved model file does not exist."""


def save_model(model: Pipeline, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(model, path)
    logger.info("Model saved to %s", path)


def load_model(path: Path) -> Pipeline:
    if not path.exists():
        logger.error("Model file not found at %s", path)
        raise ModelNotFoundError(
            f"No model found at {path}. Run training first: "
            "uv run python run.py train"
        )
    model = joblib.load(path)
    logger.info("Model loaded from %s", path)
    return model


def predict(model: Pipeline, features: pd.DataFrame) -> list[int]:
    expected = getattr(model, "n_features_in_", None)
    if expected is not None and features.shape[1] != expected:
        raise ValueError(
            f"Invalid input: expected {expected} features, got {features.shape[1]}"
        )
    predictions = model.predict(features).tolist()
    logger.info("Predictions made: %s", predictions)
    return predictions

"""Workflow orchestration only: no implementation details here."""

from production_app.config import get_settings
from production_app.data import get_target_names, load_data, split_data
from production_app.evaluation import evaluate_model
from production_app.logging_config import get_logger, setup_logging
from production_app.model_service import load_model, predict, save_model
from production_app.training import train_model

settings = get_settings()
setup_logging(settings.log_level)
logger = get_logger(__name__)


def run_training() -> dict[str, float]:
    X, y = load_data()
    X_train, X_test, y_train, y_test = split_data(
        X, y, settings.test_size, settings.random_seed
    )
    model = train_model(X_train, y_train, settings.random_seed)
    metrics = evaluate_model(model, X_test, y_test)
    save_model(model, settings.model_path)
    return metrics


def run_prediction(sample_index: int = 0) -> str:
    model = load_model(settings.model_path)  # no retraining here
    X, _ = load_data()
    if not 0 <= sample_index < len(X):
        raise ValueError(f"sample_index must be between 0 and {len(X) - 1}")
    label = predict(model, X.iloc[[sample_index]])[0]
    name = get_target_names()[label]
    logger.info("Sample %d predicted as: %s", sample_index, name)
    return name

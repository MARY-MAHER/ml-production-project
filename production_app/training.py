"""Model creation and fitting."""

import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline

from production_app.logging_config import get_logger
from production_app.preprocessing import build_preprocessor

logger = get_logger(__name__)


def build_pipeline(random_seed: int) -> Pipeline:
    return Pipeline(
        [
            ("preprocessor", build_preprocessor()),
            ("model", LogisticRegression(max_iter=1000, random_state=random_seed)),
        ]
    )


def train_model(
    X_train: pd.DataFrame, y_train: pd.Series, random_seed: int
) -> Pipeline:
    logger.info("Training started")
    pipeline = build_pipeline(random_seed)
    pipeline.fit(X_train, y_train)
    logger.info("Training finished")
    return pipeline

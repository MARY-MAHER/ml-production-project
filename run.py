"""Entry point.

Usage:
    uv run python run.py train
    uv run python run.py predict --index 5
"""

import argparse
import sys

from production_app.logging_config import get_logger
from production_app.main import run_prediction, run_training
from production_app.model_service import ModelNotFoundError

logger = get_logger("run")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Breast cancer classifier")
    sub = parser.add_subparsers(dest="command", required=True)
    sub.add_parser("train", help="Train the model and save it")
    predict_parser = sub.add_parser("predict", help="Predict using the saved model")
    predict_parser.add_argument(
        "--index", type=int, default=0, help="Row index from the dataset"
    )
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    try:
        if args.command == "train":
            metrics = run_training()
            logger.info("Training complete. Accuracy: %.4f", metrics["accuracy"])
        else:
            label = run_prediction(args.index)
            logger.info("Prediction result: %s", label)
    except (ModelNotFoundError, ValueError) as exc:  # expected failures
        logger.error("Failed: %s", exc)
        return 1
    except Exception:
        logger.exception("Unexpected error")
        raise
    return 0


if __name__ == "__main__":
    sys.exit(main())

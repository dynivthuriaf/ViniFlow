"""Train an ElasticNet model and track the experiment with MLflow."""

import argparse
import logging
import os

import mlflow
import mlflow.sklearn
import numpy as np
import pandas as pd
from mlflow.models import infer_signature
from sklearn.linear_model import ElasticNet
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import train_test_split


DATASET_URL = (
    "https://raw.githubusercontent.com/mlflow/mlflow/"
    "master/tests/datasets/winequality-red.csv"
)
LOGGER = logging.getLogger(__name__)


def evaluate(actual: pd.Series, predicted: np.ndarray) -> dict[str, float]:
    """Return the regression metrics tracked by the experiment."""
    return {
        "rmse": float(np.sqrt(mean_squared_error(actual, predicted))),
        "mae": float(mean_absolute_error(actual, predicted)),
        "r2": float(r2_score(actual, predicted)),
    }


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Train ViniFlow's ElasticNet wine-quality model."
    )
    parser.add_argument("alpha", nargs="?", type=float, default=0.5)
    parser.add_argument("l1_ratio", nargs="?", type=float, default=0.5)
    parser.add_argument("--dataset-url", default=DATASET_URL)
    return parser.parse_args()


def main() -> None:
    args = parse_args()

    tracking_uri = os.getenv("MLFLOW_TRACKING_URI", "sqlite:///mlflow.db")
    mlflow.set_tracking_uri(tracking_uri)

    experiment_name = os.getenv("MLFLOW_EXPERIMENT_NAME", "ViniFlow")
    registered_model_name = os.getenv("MLFLOW_REGISTERED_MODEL_NAME") or None
    mlflow.set_experiment(experiment_name)

    try:
        data = pd.read_csv(args.dataset_url, sep=";")
    except Exception as exc:
        raise RuntimeError(f"Unable to download the dataset: {args.dataset_url}") from exc

    train, test = train_test_split(data, test_size=0.25, random_state=42)
    train_x = train.drop(columns=["quality"]).astype(float)
    test_x = test.drop(columns=["quality"]).astype(float)
    train_y = train["quality"]
    test_y = test["quality"]

    with mlflow.start_run(run_name="elasticnet-wine-quality"):
        model = ElasticNet(
            alpha=args.alpha,
            l1_ratio=args.l1_ratio,
            random_state=42,
        )
        model.fit(train_x, train_y)
        predictions = model.predict(test_x)
        metrics = evaluate(test_y, predictions)

        mlflow.log_params(
            {
                "alpha": args.alpha,
                "l1_ratio": args.l1_ratio,
                "test_size": 0.25,
                "random_state": 42,
            }
        )
        mlflow.log_metrics(metrics)
        mlflow.sklearn.log_model(
            sk_model=model,
            name="model",
            signature=infer_signature(test_x, predictions),
            input_example=test_x.head(5),
            registered_model_name=registered_model_name,
        )

    LOGGER.info("Training complete: %s", metrics)
    print(
        f"ElasticNet(alpha={args.alpha}, l1_ratio={args.l1_ratio}) "
        f"RMSE={metrics['rmse']:.4f} MAE={metrics['mae']:.4f} "
        f"R2={metrics['r2']:.4f}"
    )


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    main()

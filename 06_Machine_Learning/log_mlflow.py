"""Log completed Snack Sense training outputs to a local or remote MLflow store."""
from __future__ import annotations

import os
from pathlib import Path

import joblib
import mlflow
import mlflow.sklearn
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "09_Results"
MODELS = ROOT / "06_Machine_Learning" / "saved_models"

METRIC_FILES = {
    "regression": RESULTS / "regression_comparison.csv",
    "classification": RESULTS / "classification_comparison.csv",
}


def log_results() -> None:
    os.chdir(ROOT)
    mlflow.set_tracking_uri(
        os.environ.get("MLFLOW_TRACKING_URI", "file:./mlruns")
    )
    mlflow.set_experiment(
        os.environ.get("MLFLOW_EXPERIMENT_NAME", "snack-sense")
    )

    for task, metrics_path in METRIC_FILES.items():
        if not metrics_path.is_file():
            raise FileNotFoundError(
                f"Training output is missing: {metrics_path}. "
                "Run ml_models.py first."
            )

        metrics = pd.read_csv(metrics_path)
        for _, row in metrics.iterrows():
            model_name = str(row["Model"])
            safe_name = model_name.replace(" ", "_")
            model_path = MODELS / f"{'reg' if task == 'regression' else 'clf'}_{safe_name}.joblib"

            with mlflow.start_run(run_name=f"{task}-{model_name}"):
                mlflow.set_tags(
                    {
                        "task": task,
                        "model_name": model_name,
                        "source": "github-actions-docker",
                    }
                )
                for key, value in row.items():
                    if key == "Model" or pd.isna(value):
                        continue
                    mlflow.log_metric(key.lower(), float(value))

                mlflow.log_artifact(str(metrics_path), artifact_path="results")
                if model_path.is_file():
                    model = joblib.load(model_path)
                    mlflow.sklearn.log_model(model, artifact_path="model")

    print(f"MLflow runs logged to {mlflow.get_tracking_uri()}")


if __name__ == "__main__":
    log_results()

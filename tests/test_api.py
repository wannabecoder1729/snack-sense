"""Automated API tests for the Snack Sense MLOps backend."""
from __future__ import annotations

from pathlib import Path

from fastapi.testclient import TestClient

from backend.main import MODELS_DIR, RESULTS_DIR, app


def test_root_and_health() -> None:
    assert (MODELS_DIR / "reg_Random_Forest.joblib").is_file() or list(MODELS_DIR.glob("reg_*.joblib"))
    assert (RESULTS_DIR / "run_info.csv").is_file()

    with TestClient(app) as client:
        root_res = client.get("/")
        assert root_res.status_code == 200
        assert root_res.json()["service"] == "Snack Sense MLOps API"

        health_res = client.get("/health")
        assert health_res.status_code == 200
        body = health_res.json()
        assert body["status"] == "ok"
        assert body["models_loaded"] is True
        assert body["regression_models_count"] >= 1
        assert body["classification_models_count"] >= 1


def test_metadata_metrics_and_mlflow() -> None:
    with TestClient(app) as client:
        meta_res = client.get("/metadata")
        assert meta_res.status_code == 200
        meta = meta_res.json()
        assert "Cheese puffs" in meta["products"]
        assert meta["best_regression_model"]
        assert meta["best_classification_model"]

        metrics_res = client.get("/metrics")
        assert metrics_res.status_code == 200
        metrics = metrics_res.json()
        assert len(metrics["regression_comparison"]) >= 1
        assert len(metrics["classification_comparison"]) >= 1

        mlflow_res = client.get("/mlflow/runs")
        assert mlflow_res.status_code == 200
        runs = mlflow_res.json()["runs"]
        assert len(runs) >= 1


def test_predict_with_date_and_calendar_fields() -> None:
    with TestClient(app) as client:
        res = client.post(
            "/predict",
            json={
                "product": "Cheese puffs",
                "price": 1.49,
                "advertised": 1,
                "holiday": 0,
                "date": "2026-12-05",
            },
        )
        assert res.status_code == 200
        data = res.json()
        assert data["product"] == "Cheese puffs"
        assert data["features"]["Month"] == 12
        # 2026-12-05 is a Saturday -> SAS weekday 7, weekend 1
        assert data["features"]["Weekday"] == 7
        assert data["features"]["Weekend"] == 1
        assert data["predicted_qty_sold"] >= 0
        assert data["estimated_revenue"] >= 0
        assert data["predicted_sales_category"] in {"No Sales", "Low", "Medium", "High"}

        res_explicit = client.post(
            "/predict",
            json={
                "product": "Buttery popcorn",
                "price": 0.99,
                "advertised": 0,
                "holiday": 0,
                "month": 6,
                "weekday": 3,
                "regression_model": "Linear Regression",
                "classification_model": "Decision Tree",
            },
        )
        assert res_explicit.status_code == 200
        explicit_data = res_explicit.json()
        assert explicit_data["regression_model"] == "Linear Regression"
        assert explicit_data["classification_model"] == "Decision Tree"
        assert explicit_data["features"]["Weekend"] == 0


def test_predict_batch_and_validation_errors() -> None:
    with TestClient(app) as client:
        batch_res = client.post(
            "/predict/batch",
            json={
                "items": [
                    {
                        "product": "Cheese puffs",
                        "price": 1.49,
                        "advertised": 0,
                        "holiday": 0,
                        "date": "2026-12-05",
                    },
                    {
                        "product": "Tortilla chips",
                        "price": 1.99,
                        "advertised": 1,
                        "holiday": 1,
                        "month": 11,
                        "weekday": 1,
                    },
                ]
            },
        )
        assert batch_res.status_code == 200
        assert len(batch_res.json()) == 2

        invalid_res = client.post(
            "/predict",
            json={"product": "Cheese puffs", "price": 1.49},
        )
        assert invalid_res.status_code == 422

        missing_model_res = client.post(
            "/predict",
            json={
                "product": "Cheese puffs",
                "price": 1.49,
                "date": "2026-12-05",
                "regression_model": "Nonexistent Model",
            },
        )
        assert missing_model_res.status_code == 404

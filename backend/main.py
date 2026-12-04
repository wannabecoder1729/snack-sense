"""FastAPI MLOps backend for Snack Sense demand forecasting and classification."""
from __future__ import annotations

import os
from contextlib import asynccontextmanager
from datetime import date as DateType
from functools import lru_cache
from pathlib import Path
from typing import Any

import joblib
import mlflow
import numpy as np
import pandas as pd
from fastapi import FastAPI, HTTPException, Query
from fastapi.middleware.cors import CORSMiddleware
from mlflow.tracking import MlflowClient
from pydantic import BaseModel, Field, model_validator

ROOT = Path(__file__).resolve().parents[1]
RESULTS_DIR = Path(os.environ.get("SNACK_SENSE_RESULTS_DIR", ROOT / "09_Results"))
MODELS_DIR = Path(
    os.environ.get("SNACK_SENSE_MODELS_DIR", ROOT / "06_Machine_Learning" / "saved_models")
)
DATA_PATH = Path(
    os.environ.get(
        "SNACK_SENSE_DATA_PATH",
        ROOT / "04_Feature_Engineering" / "snacks_analysis.csv",
    )
)

FEATURE_COLUMNS = [
    "Product",
    "Month",
    "Weekday",
    "Price",
    "Advertised",
    "Holiday",
    "Weekend",
]


def _safe_name(model_name: str) -> str:
    return model_name.replace(" ", "_")


def _display_name(prefix: str, path: Path) -> str:
    return path.stem.removeprefix(f"{prefix}_").replace("_", " ")


def _read_run_info() -> dict[str, str]:
    info_path = RESULTS_DIR / "run_info.csv"
    if not info_path.is_file():
        return {}
    df = pd.read_csv(info_path, index_col=0)
    if "Value" not in df.columns:
        return {}
    return {str(idx): str(val) for idx, val in df["Value"].items()}


def _list_saved_models(prefix: str) -> dict[str, Path]:
    if not MODELS_DIR.is_dir():
        return {}
    return {
        _display_name(prefix, p): p
        for p in sorted(MODELS_DIR.glob(f"{prefix}_*.joblib"))
    }


@lru_cache(maxsize=8)
def _load_model_cached(model_path_str: str) -> Any:
    return joblib.load(model_path_str)


@lru_cache(maxsize=1)
def _load_known_products() -> list[str]:
    reg_models = _list_saved_models("reg")
    for path in reg_models.values():
        try:
            pipe = _load_model_cached(str(path))
            encoder = pipe.named_steps["prep"].named_transformers_["cat"].named_steps["encoder"]
            if encoder.categories_:
                return [str(p) for p in encoder.categories_[0]]
        except Exception:
            continue
    if DATA_PATH.is_file():
        df = pd.read_csv(DATA_PATH, usecols=["Product"])
        return sorted(df["Product"].dropna().astype(str).str.strip().unique().tolist())
    return []


def _get_model(task_prefix: str, requested_model: str | None, default_key: str) -> tuple[str, Any]:
    available = _list_saved_models(task_prefix)
    if not available:
        raise HTTPException(
            status_code=503,
            detail=f"No saved {task_prefix} models found in {MODELS_DIR}. Run training first.",
        )

    run_info = _read_run_info()
    model_name = requested_model or run_info.get(default_key)
    if not model_name or model_name not in available:
        if requested_model is not None:
            raise HTTPException(
                status_code=404,
                detail=f"Model '{requested_model}' not found. Available: {list(available.keys())}",
            )
        model_name = next(iter(available))

    return model_name, _load_model_cached(str(available[model_name]))


def _warm_best_models() -> None:
    """Preload the selected best models so initial requests are fast."""
    if _list_saved_models("reg"):
        _get_model("reg", None, "Best_Regression_Model")
    if _list_saved_models("clf"):
        _get_model("clf", None, "Best_Classification_Model")
    _load_known_products()


@asynccontextmanager
async def lifespan(_: FastAPI):
    _warm_best_models()
    yield


app = FastAPI(
    title="Snack Sense MLOps API",
    description=(
        "REST API for snack demand forecasting (regression) and sales-tier "
        "classification, backed by scikit-learn pipelines and MLflow tracking."
    ),
    version="1.0.0",
    lifespan=lifespan,
)

cors_origins = os.environ.get("CORS_ORIGINS", "*").split(",")
app.add_middleware(
    CORSMiddleware,
    allow_origins=[o.strip() for o in cors_origins if o.strip()],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


class PredictionRequest(BaseModel):
    product: str = Field(..., min_length=1, examples=["Cheese puffs"])
    price: float = Field(..., gt=0, examples=[1.49])
    advertised: int = Field(0, ge=0, le=1, examples=[0])
    holiday: int = Field(0, ge=0, le=1, examples=[0])
    sale_date: DateType | None = Field(
        default=None,
        alias="date",
        description="Optional ISO date (YYYY-MM-DD) used to derive month, weekday, and weekend.",
        examples=["2026-12-05"],
    )
    month: int | None = Field(default=None, ge=1, le=12, examples=[12])
    weekday: int | None = Field(
        default=None,
        ge=1,
        le=7,
        description="SAS-style weekday where 1=Sunday and 7=Saturday.",
        examples=[7],
    )
    weekend: int | None = Field(default=None, ge=0, le=1, examples=[1])
    regression_model: str | None = Field(
        default=None,
        description="Optional regression model name; defaults to best model from run_info.",
    )
    classification_model: str | None = Field(
        default=None,
        description="Optional classification model name; defaults to best model from run_info.",
    )

    model_config = {"populate_by_name": True}

    @model_validator(mode="after")
    def resolve_calendar_features(self) -> "PredictionRequest":
        if self.sale_date is not None:
            # Match ml_models.py: Python Monday=0..Sunday=6 -> SAS Sunday=1..Saturday=7
            py_dow = self.sale_date.weekday()
            sas_weekday = ((py_dow + 1) % 7) + 1
            if self.month is None:
                self.month = self.sale_date.month
            if self.weekday is None:
                self.weekday = sas_weekday
            if self.weekend is None:
                self.weekend = 1 if self.weekday in (1, 7) else 0
        else:
            if self.month is None or self.weekday is None:
                raise ValueError(
                    "Provide either 'date' (YYYY-MM-DD) or both 'month' (1-12) and 'weekday' (1-7)."
                )
            if self.weekend is None:
                self.weekend = 1 if self.weekday in (1, 7) else 0
        return self

    def to_feature_row(self) -> dict[str, Any]:
        return {
            "Product": self.product.strip(),
            "Month": int(self.month),
            "Weekday": int(self.weekday),
            "Price": float(self.price),
            "Advertised": int(self.advertised),
            "Holiday": int(self.holiday),
            "Weekend": int(self.weekend),
        }


class BatchPredictionRequest(BaseModel):
    items: list[PredictionRequest] = Field(..., min_length=1, max_length=500)


class PredictionResponse(BaseModel):
    product: str
    features: dict[str, Any]
    regression_model: str
    predicted_qty_sold: float
    estimated_revenue: float
    classification_model: str
    predicted_sales_category: str
    category_probabilities: dict[str, float] | None = None


def _run_prediction(item: PredictionRequest) -> PredictionResponse:
    reg_name, reg_pipe = _get_model("reg", item.regression_model, "Best_Regression_Model")
    clf_name, clf_pipe = _get_model("clf", item.classification_model, "Best_Classification_Model")

    row = item.to_feature_row()
    frame = pd.DataFrame([row], columns=FEATURE_COLUMNS)

    raw_qty = float(reg_pipe.predict(frame)[0])
    qty_sold = round(float(np.clip(raw_qty, 0.0, None)), 3)
    estimated_revenue = round(qty_sold * float(item.price), 2)

    category = str(clf_pipe.predict(frame)[0])
    probabilities: dict[str, float] | None = None
    if hasattr(clf_pipe, "predict_proba"):
        probs = clf_pipe.predict_proba(frame)[0]
        classes = [str(c) for c in clf_pipe.classes_]
        probabilities = {
            cls: round(float(prob), 4) for cls, prob in zip(classes, probs)
        }

    return PredictionResponse(
        product=row["Product"],
        features=row,
        regression_model=reg_name,
        predicted_qty_sold=qty_sold,
        estimated_revenue=estimated_revenue,
        classification_model=clf_name,
        predicted_sales_category=category,
        category_probabilities=probabilities,
    )


@app.get("/")
def root() -> dict[str, Any]:
    return {
        "service": "Snack Sense MLOps API",
        "version": app.version,
        "docs": "/docs",
        "health": "/health",
        "endpoints": [
            "/health",
            "/metadata",
            "/metrics",
            "/mlflow/runs",
            "/predict",
            "/predict/batch",
        ],
    }


@app.get("/health")
def health() -> dict[str, Any]:
    reg_models = _list_saved_models("reg")
    clf_models = _list_saved_models("clf")
    run_info = _read_run_info()
    ready = bool(reg_models and clf_models)
    return {
        "status": "ok" if ready else "degraded",
        "models_loaded": ready,
        "regression_models_count": len(reg_models),
        "classification_models_count": len(clf_models),
        "best_regression_model": run_info.get("Best_Regression_Model"),
        "best_classification_model": run_info.get("Best_Classification_Model"),
        "mlflow_tracking_uri": os.environ.get("MLFLOW_TRACKING_URI", "file:./mlruns"),
        "mlflow_experiment_name": os.environ.get("MLFLOW_EXPERIMENT_NAME", "snack-sense"),
    }


@app.get("/metadata")
def metadata() -> dict[str, Any]:
    run_info = _read_run_info()
    return {
        "features": FEATURE_COLUMNS,
        "products": _load_known_products(),
        "regression_models": list(_list_saved_models("reg").keys()),
        "classification_models": list(_list_saved_models("clf").keys()),
        "best_regression_model": run_info.get("Best_Regression_Model"),
        "best_classification_model": run_info.get("Best_Classification_Model"),
        "run_info": run_info,
    }


@app.get("/metrics")
def metrics() -> dict[str, Any]:
    def _read_csv_records(filename: str) -> list[dict[str, Any]]:
        path = RESULTS_DIR / filename
        if not path.is_file():
            return []
        df = pd.read_csv(path)
        if "Unnamed: 0" in df.columns:
            df = df.rename(columns={"Unnamed: 0": "label"})
        df = df.astype(object).where(pd.notna(df), None)
        return df.to_dict(orient="records")

    return {
        "run_info": _read_run_info(),
        "regression_comparison": _read_csv_records("regression_comparison.csv"),
        "classification_comparison": _read_csv_records("classification_comparison.csv"),
        "classification_per_class": _read_csv_records("classification_per_class.csv"),
        "feature_importance": _read_csv_records("feature_importance.csv"),
    }


@app.get("/mlflow/runs")
def mlflow_runs(limit: int = Query(default=20, ge=1, le=100)) -> dict[str, Any]:
    tracking_uri = os.environ.get("MLFLOW_TRACKING_URI", f"file:{ROOT / 'mlruns'}")
    experiment_name = os.environ.get("MLFLOW_EXPERIMENT_NAME", "snack-sense")
    try:
        mlflow.set_tracking_uri(tracking_uri)
        client = MlflowClient(tracking_uri=tracking_uri)
        experiment = client.get_experiment_by_name(experiment_name)
        if experiment is None:
            return {
                "tracking_uri": tracking_uri,
                "experiment_name": experiment_name,
                "runs": [],
            }
        runs = client.search_runs(
            experiment_ids=[experiment.experiment_id],
            max_results=limit,
            order_by=["attributes.start_time DESC"],
        )
        serialized = [
            {
                "run_id": r.info.run_id,
                "run_name": r.info.run_name,
                "status": r.info.status,
                "tags": {
                    k: v
                    for k, v in r.data.tags.items()
                    if not k.startswith("mlflow.")
                },
                "metrics": r.data.metrics,
            }
            for r in runs
        ]
        return {
            "tracking_uri": tracking_uri,
            "experiment_name": experiment_name,
            "experiment_id": experiment.experiment_id,
            "runs": serialized,
        }
    except Exception as exc:
        raise HTTPException(
            status_code=503,
            detail=f"Unable to query MLflow tracking store: {exc}",
        ) from exc


@app.post("/predict", response_model=PredictionResponse)
def predict(request: PredictionRequest) -> PredictionResponse:
    return _run_prediction(request)


@app.post("/predict/batch", response_model=list[PredictionResponse])
def predict_batch(request: BatchPredictionRequest) -> list[PredictionResponse]:
    return [_run_prediction(item) for item in request.items]

# Snack Sense - Snack Sales Analysis and Predictive Intelligence

Data science and MLOps project: SAS for preprocessing, EDA, feature engineering and statistics; Python (`scikit-learn`, `MLflow`, `FastAPI`) for machine learning, experiment tracking, and API serving deployed to Render via GitHub Actions CI/CD.

## Project structure

- `01_Data_Collection/`: raw data
- `02_Data_Preprocessing/`, `03_EDA/`, `04_Feature_Engineering/`, `05_Statistical_Analysis/`: SAS programs and engineered data
- `06_Machine_Learning/ml_models.py`: regression and classification training
- `06_Machine_Learning/log_mlflow.py`: logs comparison metrics, model artifacts and result CSVs to MLflow
- `backend/main.py`: FastAPI MLOps inference & observability API (`/health`, `/metadata`, `/metrics`, `/mlflow/runs`, `/predict`, `/predict/batch`)
- `tests/test_api.py`: automated API and model inference tests
- `Dockerfile`: builds the trained models, logs MLflow runs, and serves the FastAPI backend
- `render.yaml`: Render Blueprint configuration for the Docker web service
- `.github/workflows/ci-cd.yml`: GitHub Actions CI/CD pipeline (train, MLflow log, test, GHCR publish, Render deploy)
- `09_Results/`: generated metrics and charts

## Run locally

1. Run the SAS programs in order (SAS Studio) to create `04_Feature_Engineering/snacks_analysis.csv` (already committed in the repo).
2. Install dependencies: `python -m pip install -r requirements.txt`.
3. Train models: `python 06_Machine_Learning/ml_models.py`.
4. Log the training outputs: `python 06_Machine_Learning/log_mlflow.py`.
5. Run API tests: `pytest -v`.
6. Start the FastAPI backend: `uvicorn backend.main:app --host 0.0.0.0 --port 10000`.
7. Open interactive API docs at `http://localhost:10000/docs`, or open the local MLflow UI with `mlflow ui --backend-store-uri ./mlruns`.

By default, MLflow writes to `./mlruns`. Set `MLFLOW_TRACKING_URI` to use a remote tracking server, and optionally set `MLFLOW_EXPERIMENT_NAME` to change the experiment.

## API endpoints

- `GET /health` — readiness check, loaded model counts, and active best models
- `GET /metadata` — known product names, available regression/classification models, and run info
- `GET /metrics` — model comparison tables, per-class metrics, and Random Forest feature importances
- `GET /mlflow/runs` — recent MLflow experiment runs and logged metrics
- `POST /predict` — single-item demand (`predicted_qty_sold`, `estimated_revenue`) and `Sales_Category` prediction
- `POST /predict/batch` — batch prediction endpoint (up to 500 items)

Example prediction request:

```sh
curl -X POST http://localhost:10000/predict \
  -H "Content-Type: application/json" \
  -d '{"product":"Cheese puffs","price":1.49,"advertised":1,"holiday":0,"date":"2026-12-05"}'
```

## Docker

Build and run the MLOps backend container (models are trained and logged to MLflow during image build):

```sh
docker build -t snack-sense .
docker run --rm -p 10000:10000 snack-sense
```

To run only the training & MLflow logging step and export outputs to your host:

```sh
docker run --rm \
  -v "$PWD/09_Results:/app/09_Results" \
  -v "$PWD/mlruns:/app/mlruns" \
  -v "$PWD/06_Machine_Learning/saved_models:/app/06_Machine_Learning/saved_models" \
  snack-sense \
  sh -c "python 06_Machine_Learning/ml_models.py && python 06_Machine_Learning/log_mlflow.py"
```

## GitHub Actions CI/CD & Render Deployment

`.github/workflows/ci-cd.yml` runs three stages:

1. **Train, log MLflow, and test backend (`train-and-validate`)**: runs on PRs and pushes to `main`. Validates syntax and dataset presence, builds the Docker image, trains models and logs runs to MLflow, executes `pytest -v`, performs an HTTP smoke test against the running FastAPI container, and uploads `09_Results/`, `mlruns/`, and `06_Machine_Learning/saved_models/` as workflow artifacts.
2. **Publish image (`publish-image`)**: runs on pushes/manual dispatches to `main` and publishes `ghcr.io/wannabecoder1729/snack-sense:latest` and `:<sha>`.
3. **Deploy backend to Render (`deploy-render`)**: triggers Render deployment via the `RENDER_DEPLOY_HOOK_URL` secret after CI and image publishing pass.

### Setting up Render

1. In the [Render Dashboard](https://dashboard.render.com/), create a **New -> Blueprint** (or **New -> Web Service**) connected to `wannabecoder1729/snack-sense`. Render will detect `render.yaml` (`runtime: docker`, `healthCheckPath: /health`, `autoDeploy: false`).
2. Once the service is created, open **Settings -> Deploy Hook** in Render and copy the Deploy Hook URL.
3. In your GitHub repository, go to **Settings -> Secrets and variables -> Actions -> New repository secret**, create `RENDER_DEPLOY_HOOK_URL`, and paste the Render Deploy Hook URL.
4. Push to `main` (or trigger **Actions -> Snack Sense MLOps CI/CD -> Run workflow**) to run the full MLOps pipeline and automatically deploy the backend on Render.

The SAS programs require a SAS licence and are not executed in CI.

## Method notes

- Chronological split: the Python training script uses the first 80% of distinct dates for training and the remaining dates for testing.
- The classifier excludes `QtySold` and `Estimated_Revenue` from its inputs to avoid target leakage.

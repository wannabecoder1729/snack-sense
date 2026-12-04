# Snack Sense - Snack Sales Analysis and Predictive Intelligence

Data science course project: SAS for preprocessing, EDA, feature engineering and statistics; Python (scikit-learn) for machine learning.

## Project structure

- `01_Data_Collection/`: raw data
- `02_Data_Preprocessing/`, `03_EDA/`, `04_Feature_Engineering/`, `05_Statistical_Analysis/`: SAS programs and engineered data
- `06_Machine_Learning/ml_models.py`: regression and classification training
- `06_Machine_Learning/log_mlflow.py`: logs comparison metrics, model artifacts and result CSVs to MLflow
- `08_Dashboard/build_dashboard.py`: HTML dashboard
- `09_Results/`: generated metrics and charts

## Run locally

1. Run the SAS programs in order (SAS Studio) to create `04_Feature_Engineering/snacks_analysis.csv`.
2. Install dependencies: `python -m pip install -r requirements.txt`.
3. Train models: `python 06_Machine_Learning/ml_models.py`.
4. Log the training outputs: `python 06_Machine_Learning/log_mlflow.py`.
5. Open the local MLflow UI with `mlflow ui --backend-store-uri ./mlruns`.

By default, MLflow writes to `./mlruns`. Set `MLFLOW_TRACKING_URI` to use a remote tracking server, and optionally set `MLFLOW_EXPERIMENT_NAME` to change the experiment.

## Docker

Build and run the training container from the repository root:

```sh
docker build -t snack-sense .
docker run --rm \
  -v "$PWD/09_Results:/app/09_Results" \
  -v "$PWD/mlruns:/app/mlruns" \
  -v "$PWD/06_Machine_Learning/saved_models:/app/06_Machine_Learning/saved_models" \
  snack-sense
```

The container trains the models, writes result CSVs/charts and saved models, then logs each model run to MLflow. The engineered CSV must exist before building/running.

## GitHub Actions CI/CD

`.github/workflows/ci-cd.yml` validates the input dataset, builds the Docker image, runs training and MLflow logging, and stores results, models and MLflow tracking data as a workflow artifact. Pull requests and pushes to `main` run the training job. Successful pushes to `main` also publish `ghcr.io/wannabecoder1729/snack-sense:latest` and a commit-tagged image. The publish job uses the repository's `GITHUB_TOKEN` with package write permission.

Pull the published image with:

```sh
docker pull ghcr.io/wannabecoder1729/snack-sense:latest
```

The SAS programs require a SAS licence and are not executed in CI.

## Method notes

- Chronological split: the Python training script uses the first 80% of distinct dates for training and the remaining dates for testing.
- The classifier excludes `QtySold` and `Estimated_Revenue` from its inputs to avoid target leakage.

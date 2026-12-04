FROM python:3.11-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    MPLBACKEND=Agg \
    MLFLOW_TRACKING_URI=file:/app/mlruns \
    MLFLOW_EXPERIMENT_NAME=snack-sense

WORKDIR /app

COPY requirements.txt ./
RUN pip install --no-cache-dir -r requirements.txt

COPY . .

CMD ["sh", "-c", "python 06_Machine_Learning/ml_models.py && python 06_Machine_Learning/log_mlflow.py"]

FROM python:3.11-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    MPLBACKEND=Agg \
    MLFLOW_TRACKING_URI=file:/app/mlruns \
    MLFLOW_EXPERIMENT_NAME=snack-sense \
    PORT=10000

WORKDIR /app

COPY requirements.txt ./
RUN pip install --no-cache-dir -r requirements.txt

COPY . .

# Train models and log experiment runs during image build so the service starts ready to serve.
RUN python 06_Machine_Learning/ml_models.py && python 06_Machine_Learning/log_mlflow.py

EXPOSE 10000

CMD ["sh", "-c", "uvicorn backend.main:app --host 0.0.0.0 --port ${PORT:-10000}"]

import time
import numpy as np
from fastapi import FastAPI, Response, HTTPException
from pydantic import BaseModel
from sklearn.datasets import load_iris
from sklearn.ensemble import RandomForestClassifier
from prometheus_client import (
    Counter,
    Histogram,
    Gauge,
    generate_latest,
    CONTENT_TYPE_LATEST,
)

# 1. Define Prometheus Metrics
PREDICTION_COUNT = Counter(
    "ml_predictions_total",
    "Total number of predictions made",
    ["predicted_class"],
)
PREDICTION_ERRORS = Counter(
    "ml_prediction_errors_total",
    "Total number of failed prediction requests",
)
PREDICTION_LATENCY = Histogram(
    "ml_prediction_latency_seconds",
    "Time spent running model inference",
    buckets=[0.001, 0.005, 0.01, 0.025, 0.05, 0.1, 0.25, 0.5],
)
MODEL_ACCURACY = Gauge(
    "ml_model_training_accuracy",
    "Training accuracy of the loaded model",
)

# 2. Train a simple model on startup
iris = load_iris()
X, y = iris.data, iris.target
class_names = iris.target_names

model = RandomForestClassifier(n_estimators=50, random_state=42)
model.fit(X, y)
MODEL_ACCURACY.set(model.score(X, y))

# 3. Initialize FastAPI
app = FastAPI(title="ML Model with Prometheus Metrics")


class IrisInput(BaseModel):
    features: list[float]  # Expects 4 floats: [sepal_len, sepal_wid, petal_len, petal_wid]


@app.get("/")
def health():
    return {"status": "ok", "model": "RandomForestClassifier-Iris"}


@app.post("/predict")
def predict(data: IrisInput):
    if len(data.features) != 4:
        PREDICTION_ERRORS.inc()
        raise HTTPException(status_code=400, detail="Expected exactly 4 features.")

    start_time = time.perf_counter()
    try:
        arr = np.array(data.features).reshape(1, -1)
        pred_idx = int(model.predict(arr)[0])
        pred_class = str(class_names[pred_idx])
        confidence = float(np.max(model.predict_proba(arr)))

        # Record metrics
        PREDICTION_COUNT.labels(predicted_class=pred_class).inc()
        return {
            "prediction": pred_class,
            "confidence": round(confidence, 4),
        }
    except Exception as e:
        PREDICTION_ERRORS.inc()
        raise HTTPException(status_code=500, detail=str(e))
    finally:
        PREDICTION_LATENCY.observe(time.perf_counter() - start_time)


@app.get("/metrics")
def metrics():
    """Endpoint scraped by Prometheus."""
    return Response(content=generate_latest(), media_type=CONTENT_TYPE_LATEST)
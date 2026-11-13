import os
import time
from contextlib import asynccontextmanager

from fastapi import FastAPI, HTTPException
from fastapi.responses import Response
from prometheus_client import CONTENT_TYPE_LATEST, generate_latest

from app.schemas import PredictionRequest, PredictionResponse
from src.metrics import (
    ACTIVE_REQUESTS,
    PREDICTIONS,
    PREDICTION_ERRORS,
    REQUEST_LATENCY,
    REQUESTS,
    SESSIONS_PROCESSED,
    TOKENS_PROCESSED,
)
from src.preprocessor import HDFSPreprocessor
from src.scorer import HDFSAnomalyScorer

scorer = None
preprocessor = None


@asynccontextmanager
async def lifespan(app: FastAPI):
    global scorer, preprocessor

    model_name = os.getenv(
        "LOGGUARD_MODEL",
        "honicky/pythia-14m-hdfs-logs",
    )
    threshold_path = os.getenv(
        "LOGGUARD_THRESHOLD",
        "artifacts/experiments/threshold.json",
    )

    scorer = HDFSAnomalyScorer(
        model_name=model_name,
        threshold_path=threshold_path,
    )
    preprocessor = HDFSPreprocessor(model_name=model_name)

    yield

    scorer = None
    preprocessor = None


app = FastAPI(
    title="LogGuard API",
    description="HDFS encoded-event anomaly detection API",
    version="1.0.0",
    lifespan=lifespan,
)


@app.get("/")
def root():
    return {"service": "LogGuard API", "docs": "/docs"}


@app.get("/health")
def health():
    return {
        "status": "healthy" if scorer is not None else "starting"
    }


@app.get("/model-info")
def model_info():
    if scorer is None:
        raise HTTPException(status_code=503, detail="Model is not loaded.")

    return {
        "model": scorer.model_name,
        "threshold": scorer.threshold,
        "max_sequence_length": scorer.max_length,
        "device": scorer.device,
        "input_format": "HDFS encoded event sequence",
    }


@app.post("/predict", response_model=PredictionResponse)
def predict(request: PredictionRequest):
    if scorer is None or preprocessor is None:
        raise HTTPException(status_code=503, detail="Model is not loaded.")

    started = time.perf_counter()
    ACTIVE_REQUESTS.inc()

    try:
        token_ids = preprocessor.encode(request.event_sequence)
        result = scorer.predict(token_ids)

        PREDICTIONS.labels(
            prediction=result["prediction"]
        ).inc()

        SESSIONS_PROCESSED.inc()
        TOKENS_PROCESSED.inc(len(token_ids))

        REQUESTS.labels(
            endpoint="/predict",
            status="success",
        ).inc()

        return result

    except ValueError as error:
        PREDICTION_ERRORS.labels(error_type="validation").inc()
        REQUESTS.labels(
            endpoint="/predict",
            status="client_error",
        ).inc()

        raise HTTPException(status_code=400, detail=str(error))

    except Exception:
        PREDICTION_ERRORS.labels(error_type="internal").inc()
        REQUESTS.labels(
            endpoint="/predict",
            status="error",
        ).inc()

        raise HTTPException(
            status_code=500,
            detail="Prediction failed.",
        )

    finally:
        REQUEST_LATENCY.observe(time.perf_counter() - started)
        ACTIVE_REQUESTS.dec()


@app.get("/metrics")
def metrics():
    return Response(
        content=generate_latest(),
        media_type=CONTENT_TYPE_LATEST,
    )

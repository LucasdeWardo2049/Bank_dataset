"""FastAPI entrypoint for Cloud Run."""

from __future__ import annotations

from contextlib import asynccontextmanager

import gradio as gr
from fastapi import FastAPI

from .inference import get_prediction_service, reload_prediction_service
from .schemas import BankMarketingInput, HealthResponse, PredictionResponse
from .types import HealthResult, PredictionResult
from .ui import create_gradio_app


@asynccontextmanager
async def lifespan(_: FastAPI):
    get_prediction_service()
    yield


app = FastAPI(
    title="Bank Marketing Conversion Prediction",
    description="FastAPI service for the operational no-duration bank marketing model.",
    version="1.0.0",
    lifespan=lifespan,
)


@app.get("/", response_model=HealthResponse)
def root() -> HealthResult:
    """Health check and model metadata endpoint."""
    return get_prediction_service().health()


@app.get("/healthz", response_model=HealthResponse)
def healthz() -> HealthResult:
    """Cloud Run-friendly health check."""
    return get_prediction_service().health()


@app.post("/reload-model", response_model=HealthResponse)
def reload_model() -> HealthResult:
    """Reload models/best_model.joblib without restarting the API process."""
    return reload_prediction_service().health()


@app.post("/predict", response_model=PredictionResponse)
def predict(payload: BankMarketingInput) -> PredictionResult:
    """Predict whether the customer is likely to subscribe to a term deposit."""
    if hasattr(payload, "model_dump"):
        payload_dict = payload.model_dump()
    else:
        payload_dict = payload.dict()
    return get_prediction_service().predict(payload_dict)


app = gr.mount_gradio_app(app, create_gradio_app(), path="/ui")


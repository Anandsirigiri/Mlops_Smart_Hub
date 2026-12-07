"""FastAPI serving application for the registered Smart EV Charging Hub overload classifier."""

import json
from contextlib import asynccontextmanager
from typing import Any, Literal

import joblib
import mlflow
import mlflow.sklearn
import pandas as pd
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

from src.config import (
    FINAL_PIPELINE_PATH,
    MLFLOW_DB_PATH,
    MODEL_METADATA_PATH,
    RAW_FEATURES,
    REGISTERED_MODEL_NAME,
)

_MODEL_STATE: dict[str, Any] = {
    "pipeline": None,
    "metadata": {},
    "source": "unloaded",
}


def load_registered_model() -> tuple[Any, dict[str, Any], str]:
    """Load the registered production model from MLflow Registry or frozen joblib artifact."""
    metadata: dict[str, Any] = {}
    if MODEL_METADATA_PATH.exists():
        metadata = json.loads(MODEL_METADATA_PATH.read_text(encoding="utf-8"))

    # Prefer MLflow Model Registry when available; fall back to frozen pipeline artifact
    if MLFLOW_DB_PATH.exists():
        try:
            mlflow.set_tracking_uri(f"sqlite:///{MLFLOW_DB_PATH.as_posix()}")
            pipeline = mlflow.sklearn.load_model(f"models:/{REGISTERED_MODEL_NAME}@production")
            return pipeline, metadata, f"mlflow://models:/{REGISTERED_MODEL_NAME}@production"
        except Exception:
            pass

    if FINAL_PIPELINE_PATH.exists():
        pipeline = joblib.load(FINAL_PIPELINE_PATH)
        return pipeline, metadata, f"file://{FINAL_PIPELINE_PATH.name}"

    raise RuntimeError("No trained model artifact found. Run training pipeline first.")


@asynccontextmanager
async def lifespan(_app: FastAPI):
    pipeline, metadata, source = load_registered_model()
    _MODEL_STATE["pipeline"] = pipeline
    _MODEL_STATE["metadata"] = metadata
    _MODEL_STATE["source"] = source
    yield


app = FastAPI(
    title="Smart EV Charging Hub Overload Risk API",
    description="Predicts whether the next 30-minute EV charging interval requires load curtailment.",
    version="1.0.0",
    lifespan=lifespan,
)


class ChargingHubInput(BaseModel):
    """Validated operational telemetry for a 30-minute EV hub interval."""

    record_id: str | None = Field(default="api_request", description="Optional record identifier (not used by model)")
    active_chargers: int = Field(..., ge=2, le=24, description="Number of active chargers (integer, 2-24)")
    mean_charging_power: float = Field(..., ge=15.0, le=90.0, description="Mean charging power (15-90 kW)")
    queued_vehicles: int = Field(..., ge=0, le=20, description="Number of queued vehicles (integer, 0-20)")
    ambient_temperature: float = Field(..., ge=20.0, le=46.0, description="Ambient temperature (20-46 C)")
    transformer_load: float = Field(..., ge=20.0, le=90.0, description="Transformer load (20-90 %)")
    cooling_efficiency: float = Field(..., ge=45.0, le=100.0, description="Cooling efficiency (45-100 %)")
    solar_contribution: float = Field(..., ge=0.0, le=120.0, description="Solar contribution (0-120 kW)")
    peak_tariff_period: Literal[0, 1] = Field(..., description="Peak tariff indicator (0 or 1)")


class PredictionOutput(BaseModel):
    record_id: str
    prediction: int
    status_label: Literal["Curtailment Required", "Normal Operation"]
    probability_curtailment: float
    model_name: str
    model_version: str


@app.get("/health")
def health() -> dict[str, Any]:
    if _MODEL_STATE["pipeline"] is None:
        pipeline, metadata, source = load_registered_model()
        _MODEL_STATE["pipeline"] = pipeline
        _MODEL_STATE["metadata"] = metadata
        _MODEL_STATE["source"] = source

    meta = _MODEL_STATE["metadata"]
    return {
        "status": "healthy",
        "model_loaded": _MODEL_STATE["pipeline"] is not None,
        "registered_model": meta.get("registered_model_name", REGISTERED_MODEL_NAME),
        "model_version": meta.get("registered_model_version", "1"),
        "selected_algorithm": meta.get("selected_model_name", "unknown"),
        "model_source": _MODEL_STATE["source"],
    }


@app.post("/predict", response_model=PredictionOutput)
def predict(payload: ChargingHubInput) -> PredictionOutput:
    if _MODEL_STATE["pipeline"] is None:
        pipeline, metadata, source = load_registered_model()
        _MODEL_STATE["pipeline"] = pipeline
        _MODEL_STATE["metadata"] = metadata
        _MODEL_STATE["source"] = source

    pipeline = _MODEL_STATE["pipeline"]
    if pipeline is None:
        raise HTTPException(status_code=503, detail="Model pipeline is not loaded.")

    row = {feat: getattr(payload, feat) for feat in RAW_FEATURES}
    input_df = pd.DataFrame([row], columns=RAW_FEATURES)

    pred_int = int(pipeline.predict(input_df)[0])
    if hasattr(pipeline, "predict_proba"):
        prob = float(pipeline.predict_proba(input_df)[0, 1])
    else:
        prob = float(pred_int)

    label: Literal["Curtailment Required", "Normal Operation"] = (
        "Curtailment Required" if pred_int == 1 else "Normal Operation"
    )
    meta = _MODEL_STATE["metadata"]

    return PredictionOutput(
        record_id=payload.record_id or "api_request",
        prediction=pred_int,
        status_label=label,
        probability_curtailment=round(prob, 4),
        model_name=meta.get("registered_model_name", REGISTERED_MODEL_NAME),
        model_version=str(meta.get("registered_model_version", "1")),
    )

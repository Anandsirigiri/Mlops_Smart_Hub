"""Automated CI/CD test suite for API validation, feature parity, data integrity, and batch CLI."""

from pathlib import Path
import numpy as np
import pandas as pd
import pytest
from fastapi.testclient import TestClient

from predict import run_batch_prediction
from src.api import app
from src.config import FEATURE_STORE_PATH, RAW_FEATURES, V1_RAW_PATH, V2_RAW_PATH
from src.features import ENGINEERED_FEATURES, EVHubFeatureEngineer


@pytest.fixture(scope="module")
def client() -> TestClient:
    with TestClient(app) as tc:
        yield tc


def test_health_endpoint(client: TestClient) -> None:
    resp = client.get("/health")
    assert resp.status_code == 200
    data = resp.json()
    assert data["status"] == "healthy"
    assert data["model_loaded"] is True


def test_valid_input_predictions(client: TestClient) -> None:
    """Valid-input test: normal operation and high-load curtailment scenarios."""
    normal_payload = {
        "record_id": "TEST_VALID_NORMAL",
        "active_chargers": 3,
        "mean_charging_power": 25.0,
        "queued_vehicles": 0,
        "ambient_temperature": 22.0,
        "transformer_load": 30.0,
        "cooling_efficiency": 95.0,
        "solar_contribution": 100.0,
        "peak_tariff_period": 0,
    }
    resp_norm = client.post("/predict", json=normal_payload)
    assert resp_norm.status_code == 200
    body_norm = resp_norm.json()
    assert body_norm["prediction"] == 0
    assert body_norm["status_label"] == "Normal Operation"

    stress_payload = {
        "record_id": "TEST_VALID_STRESS",
        "active_chargers": 23,
        "mean_charging_power": 85.0,
        "queued_vehicles": 18,
        "ambient_temperature": 44.0,
        "transformer_load": 86.0,
        "cooling_efficiency": 50.0,
        "solar_contribution": 5.0,
        "peak_tariff_period": 1,
    }
    resp_stress = client.post("/predict", json=stress_payload)
    assert resp_stress.status_code == 200
    body_stress = resp_stress.json()
    assert body_stress["prediction"] == 1
    assert body_stress["status_label"] == "Curtailment Required"


@pytest.mark.parametrize("bad_chargers", [0, 1, 25, 30])
def test_invalid_active_chargers_rejected(client: TestClient, bad_chargers: int) -> None:
    """Invalid-input test: reject active_chargers outside 2-24."""
    payload = {
        "active_chargers": bad_chargers,
        "mean_charging_power": 50.0,
        "queued_vehicles": 5,
        "ambient_temperature": 30.0,
        "transformer_load": 50.0,
        "cooling_efficiency": 75.0,
        "solar_contribution": 40.0,
        "peak_tariff_period": 1,
    }
    resp = client.post("/predict", json=payload)
    assert resp.status_code == 422


@pytest.mark.parametrize("bad_efficiency", [20.0, 44.9, 100.1, 120.0])
def test_invalid_cooling_efficiency_rejected(client: TestClient, bad_efficiency: float) -> None:
    """Invalid-input test: reject cooling_efficiency outside 45-100%."""
    payload = {
        "active_chargers": 10,
        "mean_charging_power": 50.0,
        "queued_vehicles": 5,
        "ambient_temperature": 30.0,
        "transformer_load": 50.0,
        "cooling_efficiency": bad_efficiency,
        "solar_contribution": 40.0,
        "peak_tariff_period": 1,
    }
    resp = client.post("/predict", json=payload)
    assert resp.status_code == 422


def test_feature_transformation_parity() -> None:
    """Verify training/feature-store and inference transformations are numerically identical."""
    store_df = pd.read_parquet(FEATURE_STORE_PATH).head(50)
    transformer = EVHubFeatureEngineer(feature_set="raw_plus_all_engineered").fit(store_df[RAW_FEATURES])
    recomputed = transformer.transform(store_df[RAW_FEATURES])
    for col in ENGINEERED_FEATURES:
        assert np.allclose(store_df[col].values, recomputed[col].values, atol=1e-12)


def test_datasets_exist_and_valid() -> None:
    v1 = pd.read_csv(V1_RAW_PATH)
    v2 = pd.read_csv(V2_RAW_PATH)
    assert len(v1) == 800
    assert len(v2) == 400
    for df in (v1, v2):
        assert df["active_chargers"].between(2, 24).all()
        assert df["cooling_efficiency"].between(45.0, 100.0).all()
        assert set(df["curtailment_required"].unique()).issubset({0, 1})


def test_batch_predict_cli(tmp_path: Path) -> None:
    v1_sample = pd.read_csv(V1_RAW_PATH).head(15).drop(columns=["curtailment_required"])
    in_csv = tmp_path / "unseen_input.csv"
    out_csv = tmp_path / "predictions.csv"
    v1_sample.to_csv(in_csv, index=False)

    out_df = run_batch_prediction(in_csv, out_csv)
    assert out_csv.exists()
    assert list(out_df.columns) == ["record_id", "prediction"]
    assert len(out_df) == 15
    assert set(out_df["prediction"].unique()).issubset({0, 1})

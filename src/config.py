"""Central configuration for the Smart EV Charging Hub MLOps project."""

from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent

DATA_DIR = PROJECT_ROOT / "data"
RAW_DATA_DIR = DATA_DIR / "raw"
PROCESSED_DATA_DIR = DATA_DIR / "processed"
FEATURE_STORE_DIR = DATA_DIR / "feature_store"

MODELS_DIR = PROJECT_ROOT / "models"
MLRUNS_DIR = PROJECT_ROOT / "mlruns"
MLFLOW_DB_PATH = MLRUNS_DIR / "mlflow.db"
REPORTS_DIR = PROJECT_ROOT / "reports"
FIGURES_DIR = REPORTS_DIR / "figures"

V1_RAW_PATH = RAW_DATA_DIR / "ev_hub_v1.csv"
V2_RAW_PATH = RAW_DATA_DIR / "ev_hub_v2.csv"

FEATURE_STORE_PATH = FEATURE_STORE_DIR / "ev_hub_features.parquet"
FEATURE_STORE_CSV_PATH = FEATURE_STORE_DIR / "ev_hub_features.csv"
FEATURE_COMPARISON_PATH = FEATURE_STORE_DIR / "feature_comparison.csv"
FEATURE_METADATA_PATH = FEATURE_STORE_DIR / "feature_metadata.json"

FINAL_PIPELINE_PATH = MODELS_DIR / "final_pipeline.joblib"
BASELINE_PIPELINE_PATH = MODELS_DIR / "baseline_pipeline.joblib"
MODEL_METADATA_PATH = MODELS_DIR / "model_metadata.json"

ID_COLUMN = "record_id"
TARGET_COLUMN = "curtailment_required"

RAW_FEATURES = [
    "active_chargers",
    "mean_charging_power",
    "queued_vehicles",
    "ambient_temperature",
    "transformer_load",
    "cooling_efficiency",
    "solar_contribution",
    "peak_tariff_period",
]

PHYSICAL_RANGES = {
    "active_chargers": (2.0, 24.0),       # integer
    "mean_charging_power": (15.0, 90.0),  # kW
    "queued_vehicles": (0.0, 20.0),       # integer
    "ambient_temperature": (20.0, 46.0),  # deg C
    "transformer_load": (20.0, 90.0),     # %
    "cooling_efficiency": (45.0, 100.0),  # %
    "solar_contribution": (0.0, 120.0),   # kW
    "peak_tariff_period": (0.0, 1.0),     # binary {0, 1}
}

INTEGER_FEATURES = {"active_chargers", "queued_vehicles", "peak_tariff_period"}

V1_N_RECORDS = 800
V1_SEED = 42

V2_N_RECORDS = 400
V2_SEED = 43

SPLIT_SEED = 21
TRAIN_FRAC = 0.60
VAL_FRAC = 0.20
TEST_FRAC = 0.20

NOISE_STD = 0.09
CURTAILMENT_THRESHOLD = 0.53

MLFLOW_EXPERIMENT_NAME = "ev_charging_hub_overload_risk"
REGISTERED_MODEL_NAME = "ev_hub_overload_classifier"

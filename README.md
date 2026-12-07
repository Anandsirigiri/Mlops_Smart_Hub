# Smart EV Charging Hub — Overload Risk Prediction (End-to-End MLOps)

Predicting whether the next 30-minute operating interval at a commercial EV fast-charging hub will require **load curtailment** (`curtailment_required`: `0` = Normal Operation, `1` = Curtailment Required).

## Architecture Overview

1. **Synthetic Data Generation & Versioning (`src/data_generation.py`)**
   - **V1 (Normal Operation)**: 800 records (`seed=42`), independent normalized draws from $U(0,1)$ mapped to physical ranges with rounded integer counts (`active_chargers`, `queued_vehicles`) and recomputed normalized values.
   - **V2 (Heatwave + Peak Evening Shift)**: 400 records (`seed=43`), shifted normalized draws (`active_chargers`: $U(0.25,1)$, `queued_vehicles`: $U(0.25,1)$, `ambient_temperature`: $U(0.25,1)$, `cooling_efficiency`: $U(0,0.75)$).
   - Latent risk equation with independent Gaussian noise $\mathcal{N}(0, 0.09^2)$ and threshold $\ge 0.53$.
2. **Data Pipeline & Feature Store (`src/data_pipeline.py`, `src/features.py`)**
   - Stratified 60% train / 20% validation / 20% locked test split per version (`seed=21`).
   - Leakage-free preprocessing (`SimpleImputer`, `EVHubFeatureEngineer`, `StandardScaler`) fitted strictly on training data.
   - Four domain-engineered features (`total_charging_demand_kw`, `net_grid_demand_kw`, `thermal_cooling_stress`, `total_vehicle_pressure`), 5-fold CV feature set comparison, and reusable Parquet/CSV feature store (`data/feature_store/`).
3. **Model Training, Tuning & MLflow Registry (`src/train.py`)**
   - Compares Logistic Regression (baseline & V1-only data version), Random Forest (default & tuned), XGBoost (tuned), LightGBM (tuned), and SVC (tuned).
   - Tracks data versions (SHA-256 + row counts), hyperparameters, and validation metrics in `mlruns/`.
   - Selects and registers the best model (`ev_hub_overload_classifier@production`) strictly on pooled validation **macro F1-score**, then evaluates Final Model vs. Baseline on locked V1, V2, and Pooled test sets.
4. **Prefect Orchestration, FastAPI Serving & CI/CD (`src/prefect_flow.py`, `src/api.py`, `.github/workflows/ci.yml`)**
   - Prefect `@flow` automating generation -> preprocessing/feature store -> training/evaluation.
   - FastAPI `/health` and `/predict` endpoints rejecting `active_chargers` outside `2–24` and `cooling_efficiency` outside `45–100%` (HTTP 422), returning `"Curtailment Required"` or `"Normal Operation"`.
   - GitHub Actions CI running `pytest` valid-input, invalid-input, feature-parity, and CLI tests.
5. **Batch Inference CLI (`predict.py`)**
   - Frozen pipeline inference (`models/final_pipeline.joblib`) accepting `--input` and `--output` CSV paths and writing `record_id,prediction`.

## Quickstart

```bash
# 1. Create virtual environment & install dependencies
python -m venv .venv
source .venv/bin/activate  # On Windows: .venv\Scripts\activate
pip install -r requirements.txt

# 2. Run the automated Prefect MLOps workflow (generates data, splits, feature store, MLflow runs, frozen model)
python -m src.prefect_flow

# 3. Run automated tests (valid-input, invalid-input, feature parity, CLI)
pytest -v tests/test_api_and_pipeline.py

# 4. Serve the FastAPI model & test with HTTP client
uvicorn src.api:app --host 127.0.0.1 --port 8000
python -m src.evaluate_client --base-url http://127.0.0.1:8000

# 5. Run batch inference on unseen CSV
python predict.py --input data/processed/pooled_test.csv --output predictions.csv
```

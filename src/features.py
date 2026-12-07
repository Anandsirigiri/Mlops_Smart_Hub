"""Feature engineering transformer, feature set comparison, and reusable feature store."""

import json
from pathlib import Path
from typing import Iterable

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold, cross_validate
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from src.config import (
    FEATURE_COMPARISON_PATH,
    FEATURE_METADATA_PATH,
    FEATURE_STORE_CSV_PATH,
    FEATURE_STORE_DIR,
    FEATURE_STORE_PATH,
    ID_COLUMN,
    RAW_FEATURES,
    TARGET_COLUMN,
)

ENGINEERED_FEATURES = [
    "total_charging_demand_kw",
    "net_grid_demand_kw",
    "thermal_cooling_stress",
    "total_vehicle_pressure",
]

FEATURE_SETS = {
    "raw_only": RAW_FEATURES,
    "raw_plus_demand": RAW_FEATURES + ["total_charging_demand_kw", "net_grid_demand_kw"],
    "raw_plus_thermal_queue": RAW_FEATURES + ["thermal_cooling_stress", "total_vehicle_pressure"],
    "raw_plus_all_engineered": RAW_FEATURES + ENGINEERED_FEATURES,
}


def compute_engineered_columns(df: pd.DataFrame) -> pd.DataFrame:
    """Compute domain-derived EV hub operational features without target/noise leakage."""
    out = df[RAW_FEATURES].copy()
    out["total_charging_demand_kw"] = out["active_chargers"] * out["mean_charging_power"]
    out["net_grid_demand_kw"] = out["total_charging_demand_kw"] - out["solar_contribution"]
    out["thermal_cooling_stress"] = (
        out["ambient_temperature"] * (100.0 - out["cooling_efficiency"]) / 100.0
    )
    out["total_vehicle_pressure"] = out["active_chargers"] + out["queued_vehicles"]
    return out


class EVHubFeatureEngineer(BaseEstimator, TransformerMixin):
    """Scikit-learn compatible transformer ensuring identical train/inference feature computation."""

    def __init__(self, feature_set: str = "raw_plus_all_engineered") -> None:
        self.feature_set = feature_set

    def fit(self, X: pd.DataFrame, y: Iterable | None = None):
        if self.feature_set not in FEATURE_SETS:
            raise ValueError(
                f"Unknown feature_set '{self.feature_set}'. Choose from {list(FEATURE_SETS.keys())}."
            )
        self.selected_features_ = list(FEATURE_SETS[self.feature_set])
        return self

    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        if not isinstance(X, pd.DataFrame):
            X = pd.DataFrame(X, columns=RAW_FEATURES)
        engineered = compute_engineered_columns(X)
        selected = getattr(self, "selected_features_", FEATURE_SETS[self.feature_set])
        return engineered[selected].copy()

    def get_feature_names_out(self, input_features=None):
        selected = getattr(self, "selected_features_", FEATURE_SETS[self.feature_set])
        return np.array(selected)


def compare_feature_combinations(train_df: pd.DataFrame, seed: int = 21) -> pd.DataFrame:
    """Evaluate alternative feature combinations via 5-fold CV on training data only."""
    X_train = train_df[RAW_FEATURES]
    y_train = train_df[TARGET_COLUMN].values
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=seed)

    results = []
    candidate_models = {
        "LogisticRegression": lambda: LogisticRegression(max_iter=1000, random_state=seed),
        "RandomForest": lambda: RandomForestClassifier(
            n_estimators=200, max_depth=8, random_state=seed, n_jobs=-1
        ),
    }

    for fs_name, cols in FEATURE_SETS.items():
        for model_name, model_fn in candidate_models.items():
            pipe = Pipeline(
                [
                    ("features", EVHubFeatureEngineer(feature_set=fs_name)),
                    ("scaler", StandardScaler()),
                    ("model", model_fn()),
                ]
            )
            scores = cross_validate(
                pipe,
                X_train,
                y_train,
                cv=cv,
                scoring=["f1_macro", "accuracy", "precision_macro", "recall_macro"],
            )
            results.append(
                {
                    "feature_set": fs_name,
                    "n_features": len(cols),
                    "evaluator_model": model_name,
                    "cv_f1_macro_mean": round(float(scores["test_f1_macro"].mean()), 4),
                    "cv_f1_macro_std": round(float(scores["test_f1_macro"].std()), 4),
                    "cv_accuracy_mean": round(float(scores["test_accuracy"].mean()), 4),
                    "cv_precision_macro_mean": round(float(scores["test_precision_macro"].mean()), 4),
                    "cv_recall_macro_mean": round(float(scores["test_recall_macro"].mean()), 4),
                }
            )

    comparison_df = pd.DataFrame(results).sort_values(
        by=["cv_f1_macro_mean", "cv_accuracy_mean"], ascending=False
    )
    FEATURE_STORE_DIR.mkdir(parents=True, exist_ok=True)
    comparison_df.to_csv(FEATURE_COMPARISON_PATH, index=False)
    return comparison_df


def build_and_save_feature_store(
    split_dfs: dict[str, pd.DataFrame],
    output_parquet: Path = FEATURE_STORE_PATH,
    output_csv: Path = FEATURE_STORE_CSV_PATH,
    metadata_path: Path = FEATURE_METADATA_PATH,
) -> pd.DataFrame:
    """Materialize reusable feature store table (Parquet + CSV) and feature metadata JSON."""
    FEATURE_STORE_DIR.mkdir(parents=True, exist_ok=True)
    frames = []
    transformer = EVHubFeatureEngineer(feature_set="raw_plus_all_engineered").fit(
        next(iter(split_dfs.values()))[RAW_FEATURES]
    )

    for tag, df in split_dfs.items():
        # tag format: e.g. "v1_train", "v2_val"
        version_str, split_name = tag.split("_", maxsplit=1)
        feat_df = transformer.transform(df[RAW_FEATURES])
        record = pd.concat(
            [
                df[[ID_COLUMN]].reset_index(drop=True),
                pd.DataFrame(
                    {
                        "dataset_version": [version_str.upper()] * len(df),
                        "split": [split_name] * len(df),
                    }
                ),
                feat_df.reset_index(drop=True),
                df[[TARGET_COLUMN]].reset_index(drop=True),
            ],
            axis=1,
        )
        frames.append(record)

    feature_store_df = pd.concat(frames, ignore_index=True)
    feature_store_df.to_parquet(output_parquet, index=False)
    feature_store_df.to_csv(output_csv, index=False)

    metadata = {
        "feature_store_version": "1.0.0",
        "entity_key": ID_COLUMN,
        "target": TARGET_COLUMN,
        "raw_features": RAW_FEATURES,
        "engineered_features": {
            "total_charging_demand_kw": "active_chargers * mean_charging_power (kW)",
            "net_grid_demand_kw": "total_charging_demand_kw - solar_contribution (kW)",
            "thermal_cooling_stress": "ambient_temperature * (100 - cooling_efficiency) / 100",
            "total_vehicle_pressure": "active_chargers + queued_vehicles (count)",
        },
        "feature_sets": FEATURE_SETS,
        "total_records": int(len(feature_store_df)),
        "storage_paths": {
            "parquet": str(output_parquet.relative_to(output_parquet.parents[2])),
            "csv": str(output_csv.relative_to(output_csv.parents[2])),
        },
    }
    metadata_path.write_text(json.dumps(metadata, indent=2), encoding="utf-8")
    return feature_store_df


def load_features_from_store(
    dataset_version: str | None = None,
    split: str | None = None,
    feature_set: str = "raw_plus_all_engineered",
    store_path: Path = FEATURE_STORE_PATH,
) -> tuple[pd.DataFrame, pd.Series, pd.Series]:
    """Load reusable precomputed features from the Parquet feature store."""
    df = pd.read_parquet(store_path)
    if dataset_version is not None:
        df = df[df["dataset_version"] == dataset_version.upper()]
    if split is not None:
        df = df[df["split"] == split]
    cols = FEATURE_SETS[feature_set]
    return df[cols].reset_index(drop=True), df[TARGET_COLUMN].reset_index(drop=True), df[ID_COLUMN].reset_index(drop=True)

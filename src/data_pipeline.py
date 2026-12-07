"""Data splitting (60/20/20, seed 21) and automated preprocessing pipeline (fit on train only)."""

from pathlib import Path
import joblib
import pandas as pd
from sklearn.impute import SimpleImputer
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from src.config import (
    MODELS_DIR,
    PROCESSED_DATA_DIR,
    RAW_FEATURES,
    SPLIT_SEED,
    TARGET_COLUMN,
    TEST_FRAC,
    TRAIN_FRAC,
    V1_RAW_PATH,
    V2_RAW_PATH,
    VAL_FRAC,
)
from src.features import (
    EVHubFeatureEngineer,
    build_and_save_feature_store,
    compare_feature_combinations,
)


def split_dataset(df: pd.DataFrame, seed: int = SPLIT_SEED) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Split a dataset version into 60% train, 20% val, 20% locked test using stratified sampling."""
    train_df, temp_df = train_test_split(
        df,
        test_size=(VAL_FRAC + TEST_FRAC),
        random_state=seed,
        stratify=df[TARGET_COLUMN],
    )
    val_relative_size = VAL_FRAC / (VAL_FRAC + TEST_FRAC)
    val_df, test_df = train_test_split(
        temp_df,
        test_size=(1.0 - val_relative_size),
        random_state=seed,
        stratify=temp_df[TARGET_COLUMN],
    )
    return (
        train_df.reset_index(drop=True),
        val_df.reset_index(drop=True),
        test_df.reset_index(drop=True),
    )


def build_preprocessing_pipeline(feature_set: str = "raw_plus_all_engineered") -> Pipeline:
    """Create the automated preprocessing pipeline (imputation + feature engineering + scaling)."""
    return Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="median").set_output(transform="pandas")),
            ("feature_engineer", EVHubFeatureEngineer(feature_set=feature_set)),
            ("scaler", StandardScaler()),
        ]
    )


def run_data_pipeline(
    v1_path: Path = V1_RAW_PATH,
    v2_path: Path = V2_RAW_PATH,
    processed_dir: Path = PROCESSED_DATA_DIR,
) -> dict[str, pd.DataFrame]:
    """Load V1 & V2, split 60/20/20 (seed 21), fit preprocessor on train only, and build feature store."""
    df_v1 = pd.read_csv(v1_path)
    df_v2 = pd.read_csv(v2_path)

    v1_train, v1_val, v1_test = split_dataset(df_v1, seed=SPLIT_SEED)
    v2_train, v2_val, v2_test = split_dataset(df_v2, seed=SPLIT_SEED)

    pooled_train = pd.concat([v1_train, v2_train], ignore_index=True)
    pooled_val = pd.concat([v1_val, v2_val], ignore_index=True)
    pooled_test = pd.concat([v1_test, v2_test], ignore_index=True)

    processed_dir.mkdir(parents=True, exist_ok=True)
    splits = {
        "v1_train": v1_train,
        "v1_val": v1_val,
        "v1_test": v1_test,
        "v2_train": v2_train,
        "v2_val": v2_val,
        "v2_test": v2_test,
        "pooled_train": pooled_train,
        "pooled_val": pooled_val,
        "pooled_test": pooled_test,
    }
    for name, split_df in splits.items():
        split_df.to_csv(processed_dir / f"{name}.csv", index=False)

    # Fit preprocessing pipeline ONLY on pooled_train
    preprocessor = build_preprocessing_pipeline(feature_set="raw_plus_all_engineered")
    preprocessor.fit(pooled_train[RAW_FEATURES], pooled_train[TARGET_COLUMN])
    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    joblib.dump(preprocessor, MODELS_DIR / "fitted_preprocessor.joblib")

    # Feature comparison (5-fold CV on training data only) & feature store materialization
    comparison_df = compare_feature_combinations(pooled_train, seed=SPLIT_SEED)
    version_splits = {
        k: v for k, v in splits.items() if k.startswith(("v1_", "v2_"))
    }
    feature_store_df = build_and_save_feature_store(version_splits)

    print("Data pipeline complete:")
    print(f"  V1 splits -> train: {len(v1_train)}, val: {len(v1_val)}, test: {len(v1_test)}")
    print(f"  V2 splits -> train: {len(v2_train)}, val: {len(v2_val)}, test: {len(v2_test)}")
    print(f"  Pooled    -> train: {len(pooled_train)}, val: {len(pooled_val)}, test: {len(pooled_test)}")
    print(f"  Feature store rows: {len(feature_store_df)}")
    print("  Top feature set comparison (train CV):")
    print(comparison_df.head(4).to_string(index=False))

    return splits


if __name__ == "__main__":
    run_data_pipeline()

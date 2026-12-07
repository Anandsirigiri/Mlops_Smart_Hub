"""Batch inference CLI for the frozen Smart EV Charging Hub overload classifier."""

import argparse
from pathlib import Path
import joblib
import pandas as pd

from src.config import FINAL_PIPELINE_PATH, ID_COLUMN, RAW_FEATURES


def run_batch_prediction(input_csv: Path, output_csv: Path, model_path: Path = FINAL_PIPELINE_PATH) -> pd.DataFrame:
    """Load frozen preprocessing+model pipeline and write record_id, prediction CSV."""
    if not input_csv.exists():
        raise FileNotFoundError(f"Input CSV not found: {input_csv}")
    if not model_path.exists():
        raise FileNotFoundError(f"Frozen model pipeline not found: {model_path}")

    df = pd.read_csv(input_csv)
    missing_cols = [c for c in RAW_FEATURES if c not in df.columns]
    if missing_cols:
        raise ValueError(f"Input CSV is missing required feature columns: {missing_cols}")

    record_ids = df[ID_COLUMN] if ID_COLUMN in df.columns else pd.Series(range(1, len(df) + 1), name=ID_COLUMN)

    pipeline = joblib.load(model_path)
    preds = pipeline.predict(df[RAW_FEATURES]).astype(int)

    out_df = pd.DataFrame(
        {
            "record_id": record_ids,
            "prediction": preds,
        }
    )
    output_csv.parent.mkdir(parents=True, exist_ok=True)
    out_df.to_csv(output_csv, index=False)
    return out_df


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Predict EV hub load curtailment (0/1) on unseen CSV records."
    )
    parser.add_argument("--input", required=True, type=Path, help="Path to input CSV file")
    parser.add_argument("--output", required=True, type=Path, help="Path to output CSV file")
    parser.add_argument(
        "--model",
        default=FINAL_PIPELINE_PATH,
        type=Path,
        help="Path to frozen joblib pipeline (default: models/final_pipeline.joblib)",
    )
    args = parser.parse_args()

    out_df = run_batch_prediction(args.input, args.output, args.model)
    print(f"Wrote {len(out_df)} predictions to {args.output}")
    print(out_df.head(5).to_string(index=False))


if __name__ == "__main__":
    main()

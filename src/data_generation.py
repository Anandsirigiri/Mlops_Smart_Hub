"""Synthetic dataset generation for Smart EV Charging Hub (V1 and V2)."""

from pathlib import Path
import numpy as np
import pandas as pd

from src.config import (
    CURTAILMENT_THRESHOLD,
    NOISE_STD,
    PHYSICAL_RANGES,
    RAW_DATA_DIR,
    V1_N_RECORDS,
    V1_RAW_PATH,
    V1_SEED,
    V2_N_RECORDS,
    V2_RAW_PATH,
    V2_SEED,
)


def generate_dataset(version: str, n_records: int, seed: int) -> pd.DataFrame:
    """Generate synthetic EV charging hub records for V1 (normal) or V2 (heatwave/peak).

    Parameters
    ----------
    version : str
        Dataset version identifier ("V1" or "V2").
    n_records : int
        Number of records to generate.
    seed : int
        Random seed for reproducibility.

    Returns
    -------
    pd.DataFrame
        Generated dataset with exact physical columns, record_id, and curtailment_required.
    """
    if version not in {"V1", "V2"}:
        raise ValueError(f"Unsupported dataset version: {version}")

    rng = np.random.default_rng(seed)

    if version == "V1":
        u_a = rng.uniform(0.0, 1.0, size=n_records)
        u_b = rng.uniform(0.0, 1.0, size=n_records)
        u_c = rng.uniform(0.0, 1.0, size=n_records)
        u_d = rng.uniform(0.0, 1.0, size=n_records)
        u_e = rng.uniform(0.0, 1.0, size=n_records)
        u_f = rng.uniform(0.0, 1.0, size=n_records)
        u_g = rng.uniform(0.0, 1.0, size=n_records)
    else:
        # V2: heatwave + peak evening charging demand shift
        u_a = rng.uniform(0.25, 1.0, size=n_records)
        u_b = rng.uniform(0.0, 1.0, size=n_records)
        u_c = rng.uniform(0.25, 1.0, size=n_records)
        u_d = rng.uniform(0.25, 1.0, size=n_records)
        u_e = rng.uniform(0.0, 1.0, size=n_records)
        u_f = rng.uniform(0.0, 0.75, size=n_records)
        u_g = rng.uniform(0.0, 1.0, size=n_records)

    u_h = rng.binomial(1, 0.5, size=n_records)

    # Map normalized draws to physical ranges, rounding integer counts
    def map_range(u: np.ndarray, col: str) -> np.ndarray:
        low, high = PHYSICAL_RANGES[col]
        return low + u * (high - low)

    active_chargers = np.rint(map_range(u_a, "active_chargers")).astype(int)
    mean_charging_power = map_range(u_b, "mean_charging_power")
    queued_vehicles = np.rint(map_range(u_c, "queued_vehicles")).astype(int)
    ambient_temperature = map_range(u_d, "ambient_temperature")
    transformer_load = map_range(u_e, "transformer_load")
    cooling_efficiency = map_range(u_f, "cooling_efficiency")
    solar_contribution = map_range(u_g, "solar_contribution")
    peak_tariff_period = u_h.astype(int)

    # Recompute normalized values from physical (rounded integer) values
    def normalize(vals: np.ndarray, col: str) -> np.ndarray:
        low, high = PHYSICAL_RANGES[col]
        return (vals - low) / (high - low)

    a = normalize(active_chargers, "active_chargers")
    b = normalize(mean_charging_power, "mean_charging_power")
    c = normalize(queued_vehicles, "queued_vehicles")
    d = normalize(ambient_temperature, "ambient_temperature")
    e = normalize(transformer_load, "transformer_load")
    f = normalize(cooling_efficiency, "cooling_efficiency")
    g = normalize(solar_contribution, "solar_contribution")
    h = peak_tariff_period.astype(float)

    risk_score = (
        0.18 * a
        + 0.15 * b
        + 0.12 * c
        + 0.09 * d
        + 0.16 * e
        + 0.10 * (1.0 - f)
        + 0.08 * (1.0 - g)
        + 0.05 * h
        + 0.16 * a * b
    )

    noise = rng.normal(0.0, NOISE_STD, size=n_records)
    curtailment_required = ((risk_score + noise) >= CURTAILMENT_THRESHOLD).astype(int)

    record_ids = [f"{version}_{idx:04d}" for idx in range(1, n_records + 1)]

    df = pd.DataFrame(
        {
            "record_id": record_ids,
            "active_chargers": active_chargers,
            "mean_charging_power": np.round(mean_charging_power, 6),
            "queued_vehicles": queued_vehicles,
            "ambient_temperature": np.round(ambient_temperature, 6),
            "transformer_load": np.round(transformer_load, 6),
            "cooling_efficiency": np.round(cooling_efficiency, 6),
            "solar_contribution": np.round(solar_contribution, 6),
            "peak_tariff_period": peak_tariff_period,
            "curtailment_required": curtailment_required,
        }
    )
    return df


def generate_and_save_all(output_dir: Path = RAW_DATA_DIR) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Generate and persist V1 and V2 raw CSV datasets."""
    output_dir.mkdir(parents=True, exist_ok=True)
    v1_path = output_dir / V1_RAW_PATH.name
    v2_path = output_dir / V2_RAW_PATH.name

    df_v1 = generate_dataset("V1", V1_N_RECORDS, V1_SEED)
    df_v2 = generate_dataset("V2", V2_N_RECORDS, V2_SEED)

    df_v1.to_csv(v1_path, index=False)
    df_v2.to_csv(v2_path, index=False)

    return df_v1, df_v2


def main() -> None:
    df_v1, df_v2 = generate_and_save_all()
    print(f"Generated V1: {len(df_v1)} records -> {V1_RAW_PATH}")
    print(f"  V1 positive class rate (curtailment_required=1): {df_v1['curtailment_required'].mean():.4f}")
    print(f"Generated V2: {len(df_v2)} records -> {V2_RAW_PATH}")
    print(f"  V2 positive class rate (curtailment_required=1): {df_v2['curtailment_required'].mean():.4f}")


if __name__ == "__main__":
    main()

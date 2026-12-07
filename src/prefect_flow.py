"""Prefect workflow automating dataset generation, preprocessing, training, and evaluation."""

from prefect import flow, get_run_logger, task

from src.data_generation import generate_and_save_all
from src.data_pipeline import run_data_pipeline
from src.train import train_and_evaluate


@task(name="generate-synthetic-datasets", retries=1)
def task_generate_data() -> dict[str, int]:
    logger = get_run_logger()
    df_v1, df_v2 = generate_and_save_all()
    logger.info("Generated V1 (%d rows) and V2 (%d rows)", len(df_v1), len(df_v2))
    return {"v1_rows": len(df_v1), "v2_rows": len(df_v2)}


@task(name="split-preprocess-and-feature-store")
def task_preprocess_and_features(gen_summary: dict[str, int]) -> dict[str, int]:
    logger = get_run_logger()
    splits = run_data_pipeline()
    summary = {k: len(v) for k, v in splits.items()}
    logger.info("Preprocessing & feature store completed: %s", summary)
    return summary


@task(name="train-tune-register-and-evaluate")
def task_train_and_evaluate(split_summary: dict[str, int]) -> dict:
    logger = get_run_logger()
    metadata = train_and_evaluate()
    logger.info(
        "Registered model '%s' (v%s) | Selected=%s",
        metadata["registered_model_name"],
        metadata["registered_model_version"],
        metadata["selected_model_name"],
    )
    return metadata


@flow(name="ev-charging-hub-mlops-pipeline")
def ev_hub_mlops_flow() -> dict:
    """End-to-end Prefect MLOps pipeline: data -> preprocessing/features -> train/MLflow/eval."""
    gen_summary = task_generate_data()
    split_summary = task_preprocess_and_features(gen_summary)
    metadata = task_train_and_evaluate(split_summary)
    return metadata


if __name__ == "__main__":
    result = ev_hub_mlops_flow()
    print("Prefect flow finished successfully. Selected model:", result["selected_model_name"])

"""Build the comprehensive Smart EV Charging Hub MLOps PDF report with code, outputs, charts, and snapshots."""

import json
from pathlib import Path
from xml.sax.saxutils import escape

import pandas as pd
from PIL import Image as PILImage
from reportlab.lib import colors
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
from reportlab.lib.units import inch
from reportlab.platypus import (
    Image,
    KeepTogether,
    PageBreak,
    Paragraph,
    Preformatted,
    SimpleDocTemplate,
    Spacer,
    Table,
    TableStyle,
)

from src.config import (
    FEATURE_COMPARISON_PATH,
    FIGURES_DIR,
    MODEL_METADATA_PATH,
    MODELS_DIR,
    PROJECT_ROOT,
    REPORTS_DIR,
)


def _scaled_image(path: Path, max_width: float = 7.1 * inch, max_height: float = 5.2 * inch) -> Image:
    with PILImage.open(path) as im:
        w, h = im.size
    ratio = min(max_width / w, max_height / h)
    return Image(str(path), width=w * ratio, height=h * ratio)


def _code_block(title: str, code_text: str, styles) -> list:
    return [
        Paragraph(f"<b>Code Excerpt: {escape(title)}</b>", styles["SubSection"]),
        Preformatted(code_text, styles["CodeBlock"]),
        Spacer(1, 6),
    ]


def _read_snippet(rel_path: str, start_line: int = 1, end_line: int | None = None) -> str:
    lines = (PROJECT_ROOT / rel_path).read_text(encoding="utf-8").splitlines()
    slice_lines = lines[start_line - 1 : end_line]
    out = []
    for ln in slice_lines:
        out.append(ln if len(ln) <= 96 else ln[:93] + "...")
    return "\n".join(out)


def _styled_table(data: list[list[str]], col_widths, styles) -> Table:
    wrapped_rows = []
    for r_idx, row in enumerate(data):
        cell_style = styles["TableHeader"] if r_idx == 0 else styles["TableCell"]
        wrapped_rows.append([Paragraph(escape(str(cell)), cell_style) for cell in row])

    tbl = Table(wrapped_rows, colWidths=col_widths, repeatRows=1)
    tbl.setStyle(
        TableStyle(
            [
                ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#1e293b")),
                ("ROWBACKGROUNDS", (0, 1), (-1, -1), [colors.white, colors.HexColor("#f8fafc")]),
                ("GRID", (0, 0), (-1, -1), 0.4, colors.HexColor("#cbd5e1")),
                ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
                ("TOPPADDING", (0, 0), (-1, -1), 4),
                ("BOTTOMPADDING", (0, 0), (-1, -1), 4),
                ("LEFTPADDING", (0, 0), (-1, -1), 5),
                ("RIGHTPADDING", (0, 0), (-1, -1), 5),
            ]
        )
    )
    return tbl


def build_pdf_report(outputs_log: dict[str, str] | None = None, out_pdf: Path | None = None) -> Path:
    REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    if out_pdf is None:
        out_pdf = REPORTS_DIR / "Smart_EV_Hub_MLOps_Report.pdf"

    base = getSampleStyleSheet()
    styles = {
        "Title": ParagraphStyle(
            "ReportTitle", parent=base["Title"], fontSize=20, leading=24, textColor=colors.HexColor("#0f172a"), spaceAfter=6
        ),
        "Subtitle": ParagraphStyle(
            "Subtitle", parent=base["Normal"], fontSize=10.5, leading=14, textColor=colors.HexColor("#475569"), spaceAfter=12
        ),
        "Section": ParagraphStyle(
            "Section", parent=base["Heading1"], fontSize=13.5, leading=17, textColor=colors.HexColor("#1d4ed8"), spaceBefore=10, spaceAfter=6
        ),
        "SubSection": ParagraphStyle(
            "SubSection", parent=base["Heading2"], fontSize=10.5, leading=13, textColor=colors.HexColor("#0f172a"), spaceBefore=6, spaceAfter=4
        ),
        "Body": ParagraphStyle(
            "Body", parent=base["Normal"], fontSize=9.3, leading=13, textColor=colors.HexColor("#1e293b"), spaceAfter=5
        ),
        "TableHeader": ParagraphStyle(
            "TableHeader", parent=base["Normal"], fontName="Helvetica-Bold", fontSize=8.0, leading=10.5, textColor=colors.white
        ),
        "TableCell": ParagraphStyle(
            "TableCell", parent=base["Normal"], fontName="Helvetica", fontSize=7.8, leading=10.2, textColor=colors.HexColor("#0f172a")
        ),
        "CodeBlock": ParagraphStyle(
            "CodeBlock",
            fontName="Courier",
            fontSize=6.8,
            leading=8.6,
            backColor=colors.HexColor("#f1f5f9"),
            borderColor=colors.HexColor("#cbd5e1"),
            borderWidth=0.6,
            borderPadding=6,
            textColor=colors.HexColor("#0f172a"),
        ),
        "Caption": ParagraphStyle(
            "Caption", parent=base["Normal"], fontSize=8.2, leading=11, textColor=colors.HexColor("#475569"), alignment=1, spaceAfter=8
        ),
    }

    doc = SimpleDocTemplate(
        str(out_pdf),
        pagesize=A4,
        leftMargin=0.55 * inch,
        rightMargin=0.55 * inch,
        topMargin=0.55 * inch,
        bottomMargin=0.55 * inch,
        title="Smart EV Charging Hub MLOps Solution Report",
    )

    meta = json.loads(MODEL_METADATA_PATH.read_text(encoding="utf-8"))
    val_df = pd.read_csv(MODELS_DIR / "validation_comparison.csv")
    feat_df = pd.read_csv(FEATURE_COMPARISON_PATH)
    test_eval = meta["locked_test_evaluation"]

    story = []

    # Cover / Overview
    story.append(Paragraph("Predicting Overload Risk at a Smart EV Charging Hub", styles["Title"]))
    story.append(
        Paragraph(
            "Complete End-to-End MLOps Solution: Synthetic Data Versioning, Feature Store, MLflow Optimization, Prefect Automation, GitHub Actions CI/CD, FastAPI Serving & Frozen CLI",
            styles["Subtitle"],
        )
    )
    story.append(
        Paragraph(
            "<b>Problem Overview:</b> A commercial EV fast-charging hub shares a common distribution transformer across up to 24 chargers. "
            "Combining high charging demand, ambient heatwaves, queued vehicles, and degraded cooling can push transformer loading past safe thresholds. "
            "We build and freeze a reproducible classification pipeline predicting <i>curtailment_required</i> (1 = Curtailment Required, 0 = Normal Operation) for the next 30-minute operating interval.",
            styles["Body"],
        )
    )
    story.append(_scaled_image(FIGURES_DIR / "architecture_diagram.png", max_width=7.1 * inch, max_height=3.4 * inch))
    story.append(Paragraph("Figure 1: End-to-End MLOps Architecture & Governance Gates", styles["Caption"]))

    final_pooled = test_eval["Final_Model"]["Pooled_test"]
    base_pooled = test_eval["Baseline_LogisticRegression"]["Pooled_test"]
    kpi_data = [
        ["Component / Metric", "Result / Configuration"],
        ["Datasets Generated", f"V1 (800 rows, seed 42, SHA {meta['data_versions']['V1']['sha256']}) & V2 (400 rows, seed 43, SHA {meta['data_versions']['V2']['sha256']})"],
        ["Split & Preprocessing", "60% Train / 20% Val / 20% Locked Test per version (seed 21); Train-only SimpleImputer + StandardScaler"],
        ["Feature Store", "4 engineered features saved to data/feature_store/ev_hub_features.parquet & .csv (1,200 rows)"],
        ["Selected & Registered Model", f"{meta['selected_model_name']} -> MLflow '{meta['registered_model_name']}' v{meta['registered_model_version']} (@production)"],
        ["Pooled Locked Test (Final vs Baseline)", f"Final Macro-F1 = {final_pooled['f1_macro']:.4f} (Acc {final_pooled['accuracy']:.4f}) vs Baseline Macro-F1 = {base_pooled['f1_macro']:.4f}"],
        ["Automation, CI/CD & Serving", "Prefect 3 @flow, GitHub Actions pytest CI, FastAPI (/health, /predict), predict.py CLI"],
    ]
    story.append(_styled_table(kpi_data, col_widths=[2.2 * inch, 4.9 * inch], styles=styles))
    story.append(PageBreak())

    # ================= TASK 1 =================
    story.append(Paragraph("Task 1: Dataset Creation, Versioning and Data Pipeline", styles["Section"]))
    story.append(
        Paragraph(
            "We generated <b>V1</b> (800 normal-operation records, seed 42) and <b>V2</b> (400 heatwave/peak-evening records, seed 43) using exact physical ranges. "
            "Normalized draws from U(0,1) (shifted in V2 for <i>active_chargers</i> U(0.25,1), <i>queued_vehicles</i> U(0.25,1), <i>ambient_temperature</i> U(0.25,1), and <i>cooling_efficiency</i> U(0,0.75)) "
            "are mapped to physical units, integer counts are rounded, and normalized values <i>a-h</i> are recomputed from the rounded physical values before applying the risk score equation with independent N(0, 0.09^2) noise and threshold >= 0.53. "
            "Each version is split 60/20/20 (seed 21), and the preprocessing pipeline (SimpleImputer + EVHubFeatureEngineer + StandardScaler) is fitted exclusively on training records.",
            styles["Body"],
        )
    )
    story.extend(_code_block("src/data_generation.py (Dataset Generation)", _read_snippet("src/data_generation.py", 21, 108), styles))
    story.extend(_code_block("src/data_pipeline.py (Splitting & Train-Only Preprocessing)", _read_snippet("src/data_pipeline.py", 27, 89), styles))
    story.append(
        KeepTogether(
            [
                Paragraph("<b>Task 1 Execution Snapshot & Distribution Verification:</b>", styles["SubSection"]),
                _scaled_image(FIGURES_DIR / "snap_task1_data.png", max_width=7.1 * inch, max_height=2.9 * inch),
            ]
        )
    )
    story.append(Spacer(1, 6))
    story.append(
        KeepTogether(
            [
                _scaled_image(FIGURES_DIR / "v1_vs_v2_distributions.png", max_width=7.1 * inch, max_height=4.0 * inch),
                Paragraph("Figure 2: V1 vs V2 Physical Feature Shift & Curtailment Class Rates", styles["Caption"]),
            ]
        )
    )
    story.append(PageBreak())

    # ================= TASK 2 =================
    story.append(Paragraph("Task 2: Feature Engineering and Feature Store", styles["Section"]))
    story.append(
        Paragraph(
            "To capture non-linear demand interactions without leaking target, noise, or the full simulation formula, we engineered four physical domain features inside a scikit-learn transformer (<b>EVHubFeatureEngineer</b>): "
            "(1) <b>total_charging_demand_kw</b> = active_chargers * mean_charging_power, "
            "(2) <b>net_grid_demand_kw</b> = total_charging_demand_kw - solar_contribution, "
            "(3) <b>thermal_cooling_stress</b> = ambient_temperature * (100 - cooling_efficiency) / 100, and "
            "(4) <b>total_vehicle_pressure</b> = active_chargers + queued_vehicles. "
            "Four alternative feature subsets were evaluated via 5-fold Stratified CV on training data only, and all materialized features were persisted to a reusable Parquet/CSV feature store (<i>data/feature_store/ev_hub_features.parquet</i>). "
            "Both training and inference (FastAPI & predict.py) share EVHubFeatureEngineer inside the serialized pipeline, guaranteeing zero train-serving skew.",
            styles["Body"],
        )
    )
    story.extend(_code_block("src/features.py (Feature Transformer & Store)", _read_snippet("src/features.py", 33, 128), styles))

    feat_table_data = [["Feature Set", "# Feat", "Evaluator", "CV F1-Macro", "CV Std", "CV Accuracy"]]
    for _, r in feat_df.iterrows():
        feat_table_data.append(
            [
                str(r["feature_set"]),
                str(r["n_features"]),
                str(r["evaluator_model"]),
                f"{r['cv_f1_macro_mean']:.4f}",
                f"{r['cv_f1_macro_std']:.4f}",
                f"{r['cv_accuracy_mean']:.4f}",
            ]
        )
    story.append(
        KeepTogether(
            [
                Paragraph("<b>Feature Combination Comparison (5-Fold Training CV):</b>", styles["SubSection"]),
                _styled_table(feat_table_data, col_widths=[1.8 * inch, 0.6 * inch, 1.4 * inch, 1.1 * inch, 0.9 * inch, 1.1 * inch], styles=styles),
            ]
        )
    )
    story.append(Spacer(1, 6))
    story.append(_scaled_image(FIGURES_DIR / "feature_comparison_chart.png", max_width=6.9 * inch, max_height=3.0 * inch))
    story.append(Spacer(1, 4))
    story.append(
        KeepTogether(
            [
                Paragraph("<b>Task 2 Execution Snapshot (Feature Store & Comparison):</b>", styles["SubSection"]),
                _scaled_image(FIGURES_DIR / "snap_task2_features.png", max_width=7.1 * inch, max_height=3.0 * inch),
            ]
        )
    )
    story.append(PageBreak())

    # ================= TASK 3 =================
    story.append(Paragraph("Task 3: Model Development, Performance Optimization & MLflow", styles["Section"]))
    story.append(
        Paragraph(
            "We trained five distinct model families (Logistic Regression, Random Forest, XGBoost, LightGBM, and SVC) across 8 MLflow-tracked runs, including a V1-only data version run, a Logistic Regression baseline, and GridSearchCV hyperparameter tuning on training data. "
            "All data versions (SHA-256 hashes + row counts), parameters, validation metrics (Macro F1 primary, Precision, Recall, Accuracy, ROC-AUC), and confusion matrices were logged to MLflow. "
            f"Selection was performed strictly on pooled validation data, crowning <b>{meta['selected_model_name']}</b> and registering it as <b>{meta['registered_model_name']}</b> v{meta['registered_model_version']} (@production).",
            styles["Body"],
        )
    )
    story.extend(_code_block("src/train.py (Training, Tuning, MLflow & Test Evaluation)", _read_snippet("src/train.py", 160, 260), styles))

    val_table_data = [["Candidate Model", "Data Ver.", "Val F1-Macro", "Prec", "Rec", "Acc", "V1 Val F1", "V2 Val F1"]]
    for _, r in val_df.iterrows():
        val_table_data.append(
            [
                str(r["model_name"]),
                str(r["data_version"]),
                f"{r['val_f1_macro']:.4f}",
                f"{r['val_precision_macro']:.4f}",
                f"{r['val_recall_macro']:.4f}",
                f"{r['val_accuracy']:.4f}",
                f"{r['v1_val_f1_macro']:.4f}",
                f"{r['v2_val_f1_macro']:.4f}",
            ]
        )
    story.append(
        KeepTogether(
            [
                Paragraph("<b>Validation Leaderboard (Model Selection on Validation Only):</b>", styles["SubSection"]),
                _styled_table(val_table_data, col_widths=[1.75 * inch, 1.0 * inch, 0.85 * inch, 0.65 * inch, 0.65 * inch, 0.65 * inch, 0.78 * inch, 0.78 * inch], styles=styles),
            ]
        )
    )
    story.append(Spacer(1, 6))

    test_table_data = [["Model", "Locked Test Split", "F1-Macro", "Precision", "Recall", "Accuracy", "Confusion Matrix"]]
    for m_label in ["Final_Model", "Baseline_LogisticRegression"]:
        for sp in ["V1_test", "V2_test", "Pooled_test"]:
            m = test_eval[m_label][sp]
            test_table_data.append(
                [
                    m_label,
                    sp,
                    f"{m['f1_macro']:.4f}",
                    f"{m['precision_macro']:.4f}",
                    f"{m['recall_macro']:.4f}",
                    f"{m['accuracy']:.4f}",
                    str(m["confusion_matrix"]),
                ]
            )
    story.append(
        KeepTogether(
            [
                Paragraph("<b>Locked Test Set Evaluation (V1, V2, and Pooled):</b>", styles["SubSection"]),
                _styled_table(test_table_data, col_widths=[1.7 * inch, 1.15 * inch, 0.8 * inch, 0.8 * inch, 0.75 * inch, 0.8 * inch, 1.1 * inch], styles=styles),
            ]
        )
    )
    story.append(Spacer(1, 6))
    story.append(_scaled_image(FIGURES_DIR / "model_comparison_and_cm.png", max_width=7.1 * inch, max_height=4.3 * inch))
    story.append(Spacer(1, 4))
    story.append(
        KeepTogether(
            [
                Paragraph("<b>Task 3 Execution Snapshot (MLflow & Test Results):</b>", styles["SubSection"]),
                _scaled_image(FIGURES_DIR / "snap_task3_mlflow.png", max_width=7.1 * inch, max_height=3.6 * inch),
            ]
        )
    )
    story.append(PageBreak())

    # ================= TASK 4 =================
    story.append(Paragraph("Task 4: Workflow Automation (Prefect), CI/CD & FastAPI Serving", styles["Section"]))
    story.append(
        Paragraph(
            "The end-to-end training pipeline is orchestrated via Prefect 3 (<b>ev_hub_mlops_flow</b>) chaining data generation, preprocessing/feature store creation, and MLflow training/evaluation. "
            "GitHub Actions (<i>.github/workflows/ci.yml</i>) automates pytest execution on every push/PR, verifying valid-input predictions, invalid-input rejections (active_chargers outside 2-24 and cooling_efficiency outside 45-100%), feature parity, and CLI smoke tests. "
            "The registered production model is served via FastAPI (<i>/health</i> and <i>/predict</i>), returning 'Curtailment Required' or 'Normal Operation' and HTTP 422 validation errors on out-of-range inputs.",
            styles["Body"],
        )
    )
    story.extend(_code_block("src/prefect_flow.py (Prefect Orchestration)", _read_snippet("src/prefect_flow.py", 1, 50), styles))
    story.extend(_code_block("src/api.py (FastAPI Validation & Model Serving)", _read_snippet("src/api.py", 51, 130), styles))
    story.extend(_code_block(".github/workflows/ci.yml (GitHub Actions CI)", _read_snippet(".github/workflows/ci.yml", 1, 35), styles))
    story.extend(_code_block("tests/test_api_and_pipeline.py (Valid & Invalid Input CI Tests)", _read_snippet("tests/test_api_and_pipeline.py", 22, 95), styles))
    story.append(
        KeepTogether(
            [
                Paragraph("<b>Task 4a Snapshot — Prefect Workflow Automation:</b>", styles["SubSection"]),
                _scaled_image(FIGURES_DIR / "snap_task4_prefect.png", max_width=7.1 * inch, max_height=3.2 * inch),
            ]
        )
    )
    story.append(Spacer(1, 6))
    story.append(
        KeepTogether(
            [
                Paragraph("<b>Task 4b Snapshot — Pytest CI Suite (Valid + Invalid Tests):</b>", styles["SubSection"]),
                _scaled_image(FIGURES_DIR / "snap_task4_pytest.png", max_width=7.1 * inch, max_height=4.8 * inch),
            ]
        )
    )
    story.append(Spacer(1, 6))
    story.append(
        KeepTogether(
            [
                Paragraph("<b>Task 4c Snapshot — FastAPI HTTP Client Output (2 Valid + 1 Invalid Request, No Swagger UI):</b>", styles["SubSection"]),
                _scaled_image(FIGURES_DIR / "snap_task4_api.png", max_width=7.1 * inch, max_height=6.2 * inch),
            ]
        )
    )
    story.append(PageBreak())

    # ================= TASK 5 =================
    story.append(Paragraph("Task 5: Performance Evaluation, Frozen Model & Batch CLI (predict.py)", styles["Section"]))
    story.append(
        Paragraph(
            "Before submission, the winning preprocessing + model pipeline was frozen at <i>models/final_pipeline.joblib</i> alongside MLflow Model Registry version "
            f"{meta['registered_model_version']}. The standalone CLI script <b>predict.py</b> accepts <i>--input</i> and <i>--output</i> CSV paths, ignores <i>record_id</i> as a feature, applies identical pipeline transformations, and outputs <i>record_id,prediction</i> (0/1). "
            "We verified <b>predict.py</b> both on the locked pooled test set and on an independently generated unseen dataset (150 records, seeds 999/1000).",
            styles["Body"],
        )
    )
    story.extend(_code_block("predict.py (Batch Inference CLI)", _read_snippet("predict.py", 1, 60), styles))
    story.append(
        KeepTogether(
            [
                Paragraph("<b>Task 5 Execution Snapshot (predict.py CLI & Unseen Generalization):</b>", styles["SubSection"]),
                _scaled_image(FIGURES_DIR / "snap_task5_predict.png", max_width=7.1 * inch, max_height=4.2 * inch),
            ]
        )
    )
    story.append(Spacer(1, 8))
    repo_items = [
        ["Submission Artifact", "Path in ZIP / GitHub Repository"],
        ["Data Generation & Pipeline", "src/data_generation.py, src/data_pipeline.py, src/config.py"],
        ["Raw & Split Datasets", "data/raw/ev_hub_v1.csv, data/raw/ev_hub_v2.csv, data/processed/*.csv"],
        ["Feature Engineering & Store", "src/features.py, data/feature_store/ev_hub_features.parquet, .csv, feature_comparison.csv"],
        ["Training, Tuning & MLflow", "src/train.py, mlruns/mlflow.db, models/validation_comparison.csv, models/test_evaluation.json"],
        ["Frozen Final & Baseline Models", "models/final_pipeline.joblib, models/baseline_pipeline.joblib, models/model_metadata.json"],
        ["Prefect, CI/CD & FastAPI", "src/prefect_flow.py, .github/workflows/ci.yml, src/api.py, src/evaluate_client.py, tests/"],
        ["Batch CLI & PDF Report", "predict.py, reports/Smart_EV_Hub_MLOps_Report.pdf, README.md, requirements.txt"],
    ]
    story.append(
        KeepTogether(
            [
                Paragraph("<b>GitHub Submission Inventory:</b>", styles["SubSection"]),
                _styled_table(repo_items, col_widths=[2.3 * inch, 4.8 * inch], styles=styles),
            ]
        )
    )

    doc.build(story)
    print(f"PDF Report successfully built -> {out_pdf}")
    return out_pdf


if __name__ == "__main__":
    build_pdf_report()

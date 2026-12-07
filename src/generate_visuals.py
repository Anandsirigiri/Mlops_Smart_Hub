"""Generate charts, architecture diagram, confusion matrices, and terminal execution snapshots for the PDF report."""

import json
import textwrap
from pathlib import Path

import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as patches
import numpy as np
import pandas as pd
from PIL import Image, ImageDraw, ImageFont

from src.config import (
    FEATURE_COMPARISON_PATH,
    FIGURES_DIR,
    MODEL_METADATA_PATH,
    MODELS_DIR,
    PROCESSED_DATA_DIR,
    V1_RAW_PATH,
    V2_RAW_PATH,
)

plt.rcParams.update(
    {
        "font.family": "DejaVu Sans",
        "axes.edgecolor": "#cbd5e1",
        "axes.linewidth": 0.8,
        "figure.dpi": 200,
    }
)


def create_architecture_diagram(out_path: Path) -> None:
    """Draw a clean end-to-end MLOps architecture diagram."""
    fig, ax = plt.subplots(figsize=(12, 5.2))
    ax.set_xlim(0, 12)
    ax.set_ylim(0, 5.2)
    ax.axis("off")

    ax.text(
        6.0,
        4.85,
        "Smart EV Charging Hub — End-to-End MLOps Architecture",
        ha="center",
        va="center",
        fontsize=14,
        fontweight="bold",
        color="#0f172a",
    )

    boxes = [
        (0.3, 2.5, 2.0, 1.7, "#dbeafe", "#2563eb", "1. Data Generation\n& Versioning", "V1 (800, seed 42)\nV2 (400, seed 43)\n60/20/20 Split (seed 21)"),
        (2.7, 2.5, 2.1, 1.7, "#dcfce7", "#16a34a", "2. Preprocessing &\nFeature Store", "EVHubFeatureEngineer\n4 Derived Features\nParquet + CSV Store"),
        (5.2, 2.5, 2.1, 1.7, "#fef3c7", "#d97706", "3. Model Training &\nMLflow Registry", "LogReg, RF, XGB,\nLGBM, SVC (Tuned)\nBest Model Registered"),
        (7.7, 2.5, 2.0, 1.7, "#f3e8ff", "#7c3aed", "4. Prefect & CI/CD", "Prefect @flow\nGitHub Actions\nPytest Valid/Invalid"),
        (10.0, 2.5, 1.7, 1.7, "#fee2e2", "#dc2626", "5. Serving & Batch", "FastAPI (/predict,\n/health) + Pydantic\npredict.py CLI"),
    ]

    for x, y, w, h, bg, edge, title, body in boxes:
        rect = patches.FancyBboxPatch(
            (x, y), w, h, boxstyle="round,pad=0.08,rounding_size=0.12", facecolor=bg, edgecolor=edge, linewidth=1.8
        )
        ax.add_patch(rect)
        ax.text(x + w / 2, y + h - 0.38, title, ha="center", va="center", fontsize=9.5, fontweight="bold", color="#0f172a")
        ax.text(x + w / 2, y + 0.55, body, ha="center", va="center", fontsize=8.0, color="#334155")

    arrow_xs = [(2.38, 2.62), (4.88, 5.12), (7.38, 7.62), (9.78, 9.92)]
    for x1, x2 in arrow_xs:
        ax.annotate(
            "",
            xy=(x2, 3.35),
            xytext=(x1, 3.35),
            arrowprops=dict(arrowstyle="-|>", lw=2.0, color="#475569"),
        )

    # Bottom governance bar
    gov_rect = patches.FancyBboxPatch(
        (0.3, 0.45), 11.4, 1.3, boxstyle="round,pad=0.08,rounding_size=0.12", facecolor="#f8fafc", edgecolor="#64748b", linewidth=1.3, linestyle="--"
    )
    ax.add_patch(gov_rect)
    ax.text(
        6.0,
        1.38,
        "Leakage Prevention, Reproducibility & Quality Gates",
        ha="center",
        va="center",
        fontsize=10,
        fontweight="bold",
        color="#1e293b",
    )
    ax.text(
        6.0,
        0.85,
        "Train-only fitting (SimpleImputer + StandardScaler)  |  Identical train/inference EVHubFeatureEngineer  |  "
        "Selection strictly on Validation Macro-F1\nLocked Test Set (V1, V2, Pooled)  |  Input Validation: active_chargers in [2, 24], cooling_efficiency in [45, 100]%  |  Frozen Pipeline",
        ha="center",
        va="center",
        fontsize=8.2,
        color="#475569",
    )

    plt.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)


def create_v1_v2_distribution_chart(out_path: Path) -> None:
    """Plot V1 vs V2 covariate shift and curtailment class balance."""
    v1 = pd.read_csv(V1_RAW_PATH)
    v2 = pd.read_csv(V2_RAW_PATH)

    fig, axes = plt.subplots(2, 3, figsize=(12.5, 6.8))
    shift_cols = [
        ("active_chargers", "Active Chargers (count)"),
        ("queued_vehicles", "Queued Vehicles (count)"),
        ("ambient_temperature", "Ambient Temperature (C)"),
        ("cooling_efficiency", "Cooling Efficiency (%)"),
        ("transformer_load", "Transformer Load (%)"),
    ]

    for idx, (col, label) in enumerate(shift_cols):
        ax = axes[idx // 3, idx % 3]
        ax.hist(v1[col], bins=18, density=True, alpha=0.55, label="V1 Normal (n=800)", color="#2563eb", edgecolor="white")
        ax.hist(v2[col], bins=18, density=True, alpha=0.55, label="V2 Heatwave (n=400)", color="#ea580c", edgecolor="white")
        ax.set_title(label, fontsize=10, fontweight="bold")
        ax.set_ylabel("Density", fontsize=8.5)
        ax.grid(alpha=0.25)
        if idx == 0:
            ax.legend(fontsize=8)

    # 6th subplot: Class distribution V1 vs V2
    ax = axes[1, 2]
    v1_rate = v1["curtailment_required"].mean() * 100
    v2_rate = v2["curtailment_required"].mean() * 100
    bars = ax.bar(
        ["V1 Normal\n(n=800)", "V2 Heatwave\n(n=400)"],
        [v1_rate, v2_rate],
        color=["#2563eb", "#ea580c"],
        width=0.5,
    )
    ax.set_ylim(0, 100)
    ax.set_title("Curtailment Required Rate (%)", fontsize=10, fontweight="bold")
    ax.set_ylabel("Positive Class (%)", fontsize=8.5)
    ax.grid(axis="y", alpha=0.25)
    for bar in bars:
        h = bar.get_height()
        ax.text(bar.get_x() + bar.get_width() / 2, h + 2.5, f"{h:.1f}%", ha="center", fontsize=9, fontweight="bold")

    fig.suptitle("Task 1: Dataset V1 (Normal) vs V2 (Heatwave + Peak Shift) Distributions", fontsize=12.5, fontweight="bold", y=1.01)
    plt.tight_layout()
    ax.figure.savefig(out_path, bbox_inches="tight")
    plt.close(ax.figure)


def create_feature_comparison_chart(out_path: Path) -> None:
    """Plot 5-fold CV macro F1 across feature sets."""
    comp = pd.read_csv(FEATURE_COMPARISON_PATH)
    pivot = comp.pivot(index="feature_set", columns="evaluator_model", values="cv_f1_macro_mean")
    order = ["raw_only", "raw_plus_thermal_queue", "raw_plus_demand", "raw_plus_all_engineered"]
    pivot = pivot.reindex([o for o in order if o in pivot.index])

    ax = pivot.plot(kind="bar", figsize=(9.5, 4.2), color=["#3b82f6", "#10b981"], width=0.68)
    ax.set_title("Task 2: 5-Fold Train CV Macro F1-Score by Feature Combination", fontsize=11.5, fontweight="bold")
    ax.set_ylabel("CV Macro F1-Score", fontsize=9.5)
    ax.set_xlabel("")
    ax.set_ylim(max(0.5, float(pivot.min().min()) - 0.08), 1.0)
    ax.tick_params(axis="x", rotation=15)
    ax.grid(axis="y", alpha=0.25)
    ax.legend(title="Evaluator", fontsize=8.5)

    for container in ax.containers:
        ax.bar_label(container, fmt="%.3f", fontsize=8, padding=2)

    plt.tight_layout()
    ax.figure.savefig(out_path, bbox_inches="tight")
    plt.close(ax.figure)


def create_model_comparison_and_cm_chart(out_path: Path) -> None:
    """Plot validation leaderboard & locked test confusion matrices (Baseline vs Final Model)."""
    val_df = pd.read_csv(MODELS_DIR / "validation_comparison.csv").sort_values("val_f1_macro", ascending=True)
    meta = json.loads(MODEL_METADATA_PATH.read_text(encoding="utf-8"))
    test_eval = meta["locked_test_evaluation"]

    fig = plt.figure(figsize=(13, 8.2))
    gs = fig.add_gridspec(2, 3, height_ratios=[1.1, 1.0], hspace=0.42, wspace=0.28)

    # Top row spanning all 3 cols: Validation F1 comparison
    ax_top = fig.add_subplot(gs[0, :])
    colors = [
        "#16a34a" if name == meta["selected_model_name"] else ("#f59e0b" if "Baseline" in name else "#3b82f6")
        for name in val_df["model_name"]
    ]
    bars = ax_top.barh(val_df["model_name"], val_df["val_f1_macro"], color=colors, height=0.62)
    ax_top.set_xlim(max(0.5, float(val_df["val_f1_macro"].min()) - 0.08), 1.0)
    ax_top.set_title("Task 3: Validation Macro F1-Score Across Candidates (Selected on Validation Only)", fontsize=11.5, fontweight="bold")
    ax_top.set_xlabel("Validation Macro F1-Score", fontsize=9.5)
    ax_top.grid(axis="x", alpha=0.25)
    for bar, (_, row) in zip(bars, val_df.iterrows()):
        w = bar.get_width()
        ax_top.text(
            w + 0.004,
            bar.get_y() + bar.get_height() / 2,
            f"F1={w:.4f} | Acc={row['val_accuracy']:.4f} | {row['data_version']}",
            va="center",
            fontsize=8.3,
            fontweight="bold" if row["model_name"] == meta["selected_model_name"] else "normal",
        )

    # Bottom row: Confusion matrices for Final Model on V1_test, V2_test, Pooled_test (with Baseline F1 subtitle)
    splits = [("V1_test", "V1 Locked Test (n=160)"), ("V2_test", "V2 Locked Test (n=80)"), ("Pooled_test", "Pooled Locked Test (n=240)")]
    for idx, (split_key, title) in enumerate(splits):
        ax = fig.add_subplot(gs[1, idx])
        fm = test_eval["Final_Model"][split_key]
        bm = test_eval["Baseline_LogisticRegression"][split_key]
        cm = np.array(fm["confusion_matrix"])
        ax.imshow(cm, cmap="Blues")
        for r in range(2):
            for c in range(2):
                ax.text(
                    c,
                    r,
                    str(cm[r, c]),
                    ha="center",
                    va="center",
                    fontsize=13,
                    fontweight="bold",
                    color="white" if cm[r, c] > cm.max() * 0.55 else "#0f172a",
                )
        ax.set_xticks([0, 1])
        ax.set_yticks([0, 1])
        ax.set_xticklabels(["Pred 0", "Pred 1"], fontsize=8.5)
        ax.set_yticklabels(["True 0", "True 1"], fontsize=8.5)
        ax.set_title(
            f"{title}\nFinal F1={fm['f1_macro']:.4f} | Base F1={bm['f1_macro']:.4f}",
            fontsize=9.5,
            fontweight="bold",
        )

    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)


def render_terminal_snapshot(title: str, text_content: str, out_path: Path, max_width_chars: int = 122) -> None:
    """Render real execution output into a crisp dark-mode terminal snapshot image."""
    wrapped_lines: list[str] = []
    for raw_line in text_content.splitlines():
        if not raw_line.strip():
            wrapped_lines.append("")
        else:
            wrapped_lines.extend(textwrap.wrap(raw_line, width=max_width_chars, replace_whitespace=False) or [""])

    font_size = 15
    try:
        font = ImageFont.truetype("consola.ttf", font_size)
        title_font = ImageFont.truetype("calibrib.ttf", 16)
    except Exception:
        font = ImageFont.load_default()
        title_font = ImageFont.load_default()

    line_height = 22
    padding_x = 24
    header_h = 40
    padding_y = 18
    img_w = 1180
    img_h = header_h + padding_y * 2 + max(len(wrapped_lines), 3) * line_height

    img = Image.new("RGB", (img_w, img_h), color=(15, 23, 42))
    draw = ImageDraw.Draw(img)

    # Window title bar
    draw.rectangle([(0, 0), (img_w, header_h)], fill=(30, 41, 59))
    draw.ellipse([(16, 13), (28, 25)], fill=(239, 68, 68))
    draw.ellipse([(36, 13), (48, 25)], fill=(234, 179, 8))
    draw.ellipse([(56, 13), (68, 25)], fill=(34, 197, 94))
    draw.text((84, 11), title, fill=(226, 232, 240), font=title_font)

    y = header_h + padding_y
    for line in wrapped_lines:
        color = (226, 232, 240)
        if line.startswith("$") or line.startswith("PS "):
            color = (56, 189, 248)
        elif "PASSED" in line or "healthy" in line or "Normal Operation" in line or "Finished" in line or "Selected" in line:
            color = (74, 222, 128)
        elif "422" in line or "Curtailment Required" in line or "Invalid" in line:
            color = (251, 191, 36)
        draw.text((padding_x, y), line, fill=color, font=font)
        y += line_height

    out_path.parent.mkdir(parents=True, exist_ok=True)
    img.save(out_path)


def generate_all_charts() -> None:
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    create_architecture_diagram(FIGURES_DIR / "architecture_diagram.png")
    create_v1_v2_distribution_chart(FIGURES_DIR / "v1_vs_v2_distributions.png")
    create_feature_comparison_chart(FIGURES_DIR / "feature_comparison_chart.png")
    create_model_comparison_and_cm_chart(FIGURES_DIR / "model_comparison_and_cm.png")
    print("Generated all analytical figures in", FIGURES_DIR)


if __name__ == "__main__":
    generate_all_charts()

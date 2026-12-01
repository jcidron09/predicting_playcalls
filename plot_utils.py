"""Save model predictions and generate calibration/confusion-matrix plots."""

#Imports
from pathlib import Path
import re

import matplotlib

#Use a non-interactive backend so plots can be written on headless machines
matplotlib.use("Agg")

import matplotlib.pyplot as plt
import pandas as pd
from sklearn.calibration import calibration_curve
from sklearn.metrics import ConfusionMatrixDisplay, confusion_matrix


#Directory Setup
ROOT = Path(__file__).resolve().parent
PREDICTIONS_DIR = ROOT / "results" / "predictions"
PLOTS_DIR = ROOT / "results" / "plots"


def slugify(value: str) -> str:
    """Turn a label into a lowercase, underscore-separated filename slug."""
    # Normalize labels into safe filename components
    value = value.strip().lower().replace("+", "_")
    value = re.sub(r"\(([^)]+)\)", r"_\1", value)
    value = re.sub(r"[^a-z0-9]+", "_", value)
    return value.strip("_")


def model_slug(model_type: str, source_file: str, model_name: str | None = None) -> str:
    """Build the requested ``model_type_source_file`` filename prefix."""
    # Drop the redundant "_model" suffix and turn "(adjusted)" into "_adjusted"
    stem = Path(source_file).stem
    stem = re.sub(r"_model(?=\(|$)", "", stem)
    stem = re.sub(r"\(([^)]+)\)", r"_\1", stem)

    # Build the "<model_type>_<source_file>" prefix used by both outputs
    type_slug = slugify(model_type)
    name_slug = slugify(stem) or slugify(model_name or "model")
    return f"{type_slug}_{name_slug}"


def prediction_path(
    model_type: str,
    source_file: str,
    model_name: str | None = None,
    predictions_dir: Path = PREDICTIONS_DIR,
) -> Path:
    # Group predictions by model type, e.g. results/predictions/XGBoost/
    model_dir = Path(predictions_dir) / model_type.replace(" ", "")
    # Each model writes one parquet file named from its model type and source script
    return model_dir / f"{model_slug(model_type, source_file, model_name)}.parquet"


def save_model_predictions(
    result: dict,
    source_file: str | Path | None = None,
    predictions_dir: Path = PREDICTIONS_DIR,
) -> Path:
    """Persist the test-season predictions needed for plots.

    ``result`` is the dict returned by each model's ``run_model()``.
    """
    source_file = source_file or result["source_file"]
    path = prediction_path(
        result["model_type"],
        str(source_file),
        result.get("model_name"),
        predictions_dir,
    )
    path.parent.mkdir(parents=True, exist_ok=True)

    # Align all arrays by position before saving
    predictions = pd.DataFrame(
        {
            "y_true": pd.Series(result["y_test"]).reset_index(drop=True),
            "probs": pd.Series(result["probs"]).reset_index(drop=True),
            "play_type": pd.Series(result["play_type"]).reset_index(drop=True),
            "predicted_play": pd.Series(result["predicted_play"]).reset_index(drop=True),
        }
    )
    # Attach metadata used by the plots and summaries
    predictions["model_type"] = result["model_type"]
    predictions["model_name"] = result["model_name"]
    predictions["source_file"] = Path(source_file).name
    predictions.to_parquet(path, index=False)
    return path


def plot_model_predictions(
    prediction_file: str | Path,
    plots_dir: Path = PLOTS_DIR,
) -> list[Path]:
    """Create the confusion matrix and calibration curve for one model."""
    prediction_file = Path(prediction_file)
    df = pd.read_parquet(prediction_file)

    model_type = str(df["model_type"].iloc[0])
    source_file = str(df["source_file"].iloc[0])
    slug = model_slug(model_type, source_file)
    plots_dir = Path(plots_dir)
    plots_dir.mkdir(parents=True, exist_ok=True)

    # Build a run/pass confusion matrix
    cm = confusion_matrix(
        df["play_type"],
        df["predicted_play"],
        labels=["run", "pass"],
    )
    disp = ConfusionMatrixDisplay(
        confusion_matrix=cm,
        display_labels=["Run", "Pass"],
    )
    fig, ax = plt.subplots(figsize=(6, 6))
    disp.plot(cmap="Blues", values_format="d", ax=ax, colorbar=False)
    ax.set_title(f"{model_type} Confusion Matrix (2025 Test Season)")
    ax.set_xlabel("Predicted Play")
    ax.set_ylabel("Actual Play")
    fig.tight_layout()
    # Save the confusion-matrix PNG
    cm_path = plots_dir / f"{slug}_confusion_matrix.png"
    fig.savefig(cm_path, dpi=150, bbox_inches="tight")
    plt.close(fig)

    # Bin predicted probabilities and compare with the observed pass rate
    frac_pass, mean_pred = calibration_curve(
        df["y_true"],
        df["probs"],
        n_bins=10,
        strategy="uniform",
    )
    fig, ax = plt.subplots(figsize=(7, 7))
    ax.plot(mean_pred, frac_pass, marker="o", label=model_type)
    ax.plot([0, 1], [0, 1], linestyle="--", label="Perfect Calibration")
    ax.set_xlabel("Predicted Pass Probability")
    ax.set_ylabel("Actual Pass Rate")
    ax.set_title(f"{model_type} Calibration Curve (2025 Test Season)")
    ax.legend()
    ax.grid(alpha=0.3)
    fig.tight_layout()
    # Save the calibration-curve PNG
    calibration_path = plots_dir / f"{slug}_calibration_curve.png"
    fig.savefig(calibration_path, dpi=150, bbox_inches="tight")
    plt.close(fig)

    return [cm_path, calibration_path]


def generate_all_plots(
    predictions_dir: Path = PREDICTIONS_DIR,
    plots_dir: Path = PLOTS_DIR,
) -> list[Path]:
    """Generate plots for every saved prediction file."""
    # Plot every saved prediction file, including files inside model-type folders
    prediction_files = sorted(Path(predictions_dir).rglob("*.parquet"))
    # Fail clearly if the evaluator has not produced predictions yet
    if not prediction_files:
        raise FileNotFoundError(
            f"No prediction files found in {predictions_dir}. "
            "Run the evaluator or `python generate_plots.py` first."
        )

    # Each model returns its confusion-matrix and calibration-curve paths
    outputs = []
    for prediction_file in prediction_files:
        outputs.extend(plot_model_predictions(prediction_file, plots_dir))
    return outputs

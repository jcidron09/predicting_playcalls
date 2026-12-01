"""Run every model, save predictions/results, and generate plots.

Command-line version of ``evaluator.ipynb``.

Examples:
    python evaluator.py
    python evaluator.py --run-data-wrangler
    python evaluator.py --use-dumped-results
    python evaluator.py --no-reset-results
    python evaluator.py --skip-plots
"""

#Imports
import argparse
import contextlib
import importlib.util
import io
import shutil
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent
sys.dont_write_bytecode = True
sys.path.insert(0, str(ROOT))

from plot_utils import save_model_predictions
from wrangle_data_adjusted import wrangle_data


#Directory Setup
MODELS_DIR = ROOT / "models" / "models_for_evaluations"
RESULTS_PATH = ROOT / "results" / "experiment_results.parquet"
PREDICTIONS_DIR = ROOT / "results" / "predictions"
PLOTS_DIR = ROOT / "results" / "plots"
DUMPED_DIR = MODELS_DIR / "dumped_models"

RESULT_COLUMNS = [
    "model_name",
    "features_used",
    "model_type",
    "baseline_logloss",
    "model_logloss",
    "logloss_improvement",
    "baseline_brier",
    "model_brier",
    "brier_improvement",
    "accuracy",
    "best_drive_correct_count",
    "total_correct_plays",
]


def parse_args(argv=None):
    parser = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument(
        "--run-data-wrangler",
        action="store_true",
        help="Rebuild data/wrangled_df_adjusted.parquet before running (~10 minutes).",
    )
    parser.add_argument(
        "--use-dumped-results",
        action="store_true",
        help="Load experiment_results.parquet and predictions from dumped_models/ instead of training.",
    )
    parser.add_argument(
        "--reset-results",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Clear results/predictions/plots before running (default: true).",
    )
    parser.add_argument(
        "--skip-plots",
        action="store_true",
        help="Skip calibration curves and confusion matrices.",
    )
    return parser.parse_args(argv)


def find_dumped_results():
    """Return (scripts, results_path, predictions_dir) found inside dumped_models/."""
    # Use previously dumped results instead of re-running every model?
    # If --use-dumped-results is set AND dumped_models/ (searched recursively)
    # contains both model scripts and an experiment_results.parquet, results are
    # loaded from there. Otherwise everything is re-run.
    if not DUMPED_DIR.exists():
        return [], None, None

    # Everything is searched for recursively inside dumped_models/
    scripts = sorted(
        p
        for p in DUMPED_DIR.rglob("*.py")
        if p.name != "__init__.py" and "__pycache__" not in p.parts
    )
    results = sorted(DUMPED_DIR.rglob("experiment_results.parquet"))
    # Saved predictions/ folder anywhere inside dumped_models/
    predictions = sorted(p for p in DUMPED_DIR.rglob("predictions") if p.is_dir())

    if len(results) > 1:
        print(f"Multiple experiment_results.parquet found, using {results[0]}")

    return scripts, (results[0] if results else None), (predictions[0] if predictions else None)


def prepare_results(use_dumped, reset_results, dumped_results, dumped_predictions):
    RESULTS_PATH.parent.mkdir(parents=True, exist_ok=True)

    if use_dumped:
        shutil.copyfile(dumped_results, RESULTS_PATH)
        if dumped_predictions is not None:
            if PREDICTIONS_DIR.exists():
                shutil.rmtree(PREDICTIONS_DIR)
            shutil.copytree(dumped_predictions, PREDICTIONS_DIR)
        print(f"Loaded {RESULTS_PATH} from {dumped_results}")
    #IF TRUE, CLEARS RESULTS/PREDICTIONS/PLOTS BEFORE RUNNING (ignored when USE_DUMPED_RESULTS is active)
    elif reset_results:
        pd.DataFrame(columns=RESULT_COLUMNS).to_parquet(RESULTS_PATH, index=False)
        for stale_dir in (PREDICTIONS_DIR, PLOTS_DIR):
            if stale_dir.exists():
                shutil.rmtree(stale_dir)
        print(f"Reset {RESULTS_PATH}")


def run_models(use_dumped):
    """Run every model script (or none when using dumped results)."""
    # dumped_models/ holds saved results, so its scripts are never part of a fresh run
    scripts = (
        []
        if use_dumped
        else sorted(
            p
            for p in MODELS_DIR.rglob("*.py")
            if p.name != "__init__.py"
            and "__pycache__" not in p.parts
            and DUMPED_DIR not in p.parents
        )
    )
    print(
        "Skipping model runs (using dumped results)"
        if use_dumped
        else f"Found {len(scripts)} model scripts"
    )

    failures = []
    correctness = {}

    for index, script_path in enumerate(scripts):
        module_name = f"model_{index}"
        started = time.time()
        captured = io.StringIO()

        try:
            spec = importlib.util.spec_from_file_location(module_name, script_path)
            module = importlib.util.module_from_spec(spec)
            sys.modules[module_name] = module

            with contextlib.redirect_stdout(captured):
                spec.loader.exec_module(module)
                result = module.run_model()
                correctness[script_path] = np.asarray(result["correct"])
                save_model_predictions(result, script_path)

            status = "ok"
        except Exception as exc:
            status = "FAILED"
            failures.append((script_path, f"{type(exc).__name__}: {str(exc)[:300]}"))

        print(f"{status:<6} {time.time() - started:6.1f}s  {script_path}")

    return scripts, failures, correctness


def summarize_results(scripts, failures, use_dumped, reset_results):
    results = pd.read_parquet(RESULTS_PATH)

    if use_dumped:
        print("Results loaded from dumped_models (no scripts were run)")
    else:
        print(f"{len(scripts) - len(failures)}/{len(scripts)} model scripts ran successfully")
    print(f"{len(results)} result rows written")

    for script_path, error in failures:
        print(f"\nFAILED {script_path}: {error}")

    if reset_results and not use_dumped and len(results) != len(scripts) - len(failures):
        print("\nWarning: row count does not match the number of successful scripts")

    # Generate CSV of Results
    results.to_csv(ROOT / "results" / "experiment_results.csv")


def write_pass_rate_results():
    """Summarize predicted league-wide pass rate from saved per-play predictions."""
    # Predicted league-wide pass rate on the 2025 test season.
    # Uses the saved per-play predictions from results/predictions/<model_type>/.
    prediction_files = sorted(PREDICTIONS_DIR.rglob("*.parquet"))

    pass_rate_rows = []
    for prediction_file in prediction_files:
        predictions = pd.read_parquet(
            prediction_file,
            columns=[
                "y_true",
                "probs",
                "predicted_play",
                "model_type",
                "model_name",
                "source_file",
            ],
        )
        pass_rate_rows.append(
            {
                "model_type": predictions["model_type"].iloc[0],
                "model_name": predictions["model_name"].iloc[0],
                "source_file": predictions["source_file"].iloc[0],
                "n_test_plays": len(predictions),
                "actual_pass_rate": predictions["y_true"].mean(),
                "predicted_pass_rate": predictions["probs"].mean(),
                "predicted_pass_share": (predictions["predicted_play"] == "pass").mean(),
            }
        )

    pass_rate_columns = [
        "model_type",
        "model_name",
        "source_file",
        "n_test_plays",
        "actual_pass_rate",
        "predicted_pass_rate",
        "predicted_pass_share",
        "predicted_minus_actual",
    ]
    pass_rate_results = pd.DataFrame(pass_rate_rows, columns=pass_rate_columns)

    if not pass_rate_results.empty:
        pass_rate_results["predicted_minus_actual"] = (
            pass_rate_results["predicted_pass_rate"] - pass_rate_results["actual_pass_rate"]
        )
        pass_rate_results = pass_rate_results.sort_values(
            ["model_type", "source_file"]
        ).reset_index(drop=True)

    pass_rate_results.to_parquet(ROOT / "results" / "pass_rate_results.parquet", index=False)
    pass_rate_results.to_csv(ROOT / "results" / "pass_rate_results.csv", index=False)


def build_mistake_overlap(correctness, use_dumped):
    """Compare logistic regression vs boosting for each feature set."""
    # Compare logistic regression vs boosting for each feature set. The scripts are matched by
    # their path inside each model-type folder (e.g. logistic_regression/_.py <-> boosting/_.py).
    # same_mistakes = plays both models got wrong
    # different_mistakes = plays exactly one model got wrong
    if use_dumped:
        print(
            "Note: models were not run, so per-play correctness is unavailable; "
            "mistake_overlap will be empty."
        )

    def by_feature_set(folder_name):
        root = MODELS_DIR / folder_name
        return {
            path.relative_to(root).with_suffix(""): ok
            for path, ok in correctness.items()
            if root in path.parents
        }

    logistic = by_feature_set("logistic_regression")
    boosting = by_feature_set("boosting")

    rows = []
    for feature_set in sorted(logistic.keys() & boosting.keys()):
        lr_ok = logistic[feature_set].astype(bool)
        xgb_ok = boosting[feature_set].astype(bool)
        assert lr_ok.shape == xgb_ok.shape, (
            f"{feature_set}: models scored different numbers of plays"
        )

        rows.append(
            {
                "features_used": feature_set.as_posix(),
                "same_mistakes": int((~lr_ok & ~xgb_ok).sum()),
                "different_mistakes": int((lr_ok ^ xgb_ok).sum()),
            }
        )

    unmatched = sorted(logistic.keys() ^ boosting.keys())
    if unmatched:
        print(
            "No matching model in the other folder (or it failed):",
            [p.as_posix() for p in unmatched],
        )

    return pd.DataFrame(rows)


def generate_plots():
    prediction_files = list(PREDICTIONS_DIR.rglob("*.parquet"))
    plot_script = ROOT / "generate_plots.py"

    if prediction_files:
        command = [sys.executable, str(plot_script), "--use-saved-predictions"]
    else:
        print("No saved predictions found; generating them from dumped models.")
        command = [sys.executable, str(plot_script)]

    subprocess.run(command, check=True)


def main(argv=None):
    args = parse_args(argv)

    #IF TRUE, REBUILDS data/wrangled_df_adjusted.parquet BEFORE RUNNING (~10 minutes)
    if args.run_data_wrangler:
        wrangle_data()

    dumped_scripts, dumped_results, dumped_predictions = find_dumped_results()
    use_dumped = (
        args.use_dumped_results
        and dumped_results is not None
        and len(dumped_scripts) > 0
    )

    if use_dumped:
        print(f"Using dumped results: {len(dumped_scripts)} models + {dumped_results}")
    elif args.use_dumped_results:
        print(
            f"--use-dumped-results was set but {DUMPED_DIR} has no model scripts "
            "or no experiment_results.parquet; re-running all models instead."
        )
    else:
        print("Re-running all models.")

    prepare_results(use_dumped, args.reset_results, dumped_results, dumped_predictions)

    scripts, failures, correctness = run_models(use_dumped)
    summarize_results(scripts, failures, use_dumped, args.reset_results)
    write_pass_rate_results()

    mistake_overlap = build_mistake_overlap(correctness, use_dumped)
    if not mistake_overlap.empty:
        print("\nMistake overlap:")
        print(mistake_overlap.to_string(index=False))

    if args.skip_plots:
        print("Skipping plots (--skip-plots).")
    else:
        generate_plots()


if __name__ == "__main__":
    main()

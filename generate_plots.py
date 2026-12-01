"""Generate calibration-curve and confusion-matrix PNGs for every model.

By default, trained models are loaded from
``models/models_for_evaluations/dumped_models/``. If a model has not been dumped
yet, it is trained and saved before the plots are generated.

Typical workflows:
    python generate_plots.py                          # load dumped models, then plot
    python generate_plots.py --run-models             # retrain every model, then plot
    python generate_plots.py --use-saved-predictions  # plot existing predictions only
"""

#Imports
import argparse
import contextlib
import importlib.util
import io
import sys
from pathlib import Path

import pandas as pd

from plot_utils import generate_all_plots, save_model_predictions


#Directory Setup
ROOT = Path(__file__).resolve().parent
MODELS_DIR = ROOT / "models" / "models_for_evaluations"
RESULTS_PATH = ROOT / "results" / "experiment_results.parquet"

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


def ensure_results_file() -> None:
    """Create an empty results table if the model scripts have not run yet."""
    # Model scripts append to this file, so it must exist before they run
    if RESULTS_PATH.exists():
        return
    RESULTS_PATH.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(columns=RESULT_COLUMNS).to_parquet(RESULTS_PATH, index=False)
    print(f"Created empty {RESULTS_PATH}")


def run_all_models(use_dumped_model: bool) -> list[tuple[Path, str]]:
    """Run every model script and persist its test-season predictions."""
    # Find every model script, skipping package files and caches
    scripts = sorted(
        path
        for path in MODELS_DIR.rglob("*.py")
        if path.name != "__init__.py" and "__pycache__" not in path.parts
    )
    source = "dumped models" if use_dumped_model else "scratch"
    print(f"Found {len(scripts)} model scripts ({source})")

    # Run each script in isolation so one failure does not stop the rest
    failures = []
    for index, script_path in enumerate(scripts):
        module_name = f"plot_model_{index}"
        captured = io.StringIO()
        try:
            spec = importlib.util.spec_from_file_location(module_name, script_path)
            module = importlib.util.module_from_spec(spec)
            sys.modules[module_name] = module

            # Keep model output out of the console; only status lines are shown
            with contextlib.redirect_stdout(captured):
                spec.loader.exec_module(module)
                result = module.run_model(use_dumped_model=use_dumped_model)

            # Save the per-play predictions needed for the plots
            prediction_file = save_model_predictions(result, script_path)
            print(f"ok      {script_path} -> {prediction_file.name}")
        except Exception as exc:
            failures.append((script_path, f"{type(exc).__name__}: {exc}"))
            print(f"FAILED  {script_path}: {type(exc).__name__}: {exc}")

    return failures


def parse_args(argv=None):
    parser = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    # Only one model source can be selected at a time
    group = parser.add_mutually_exclusive_group()
    group.add_argument(
        "--run-models",
        action="store_true",
        help="Train every model from scratch, then generate the plots.",
    )
    group.add_argument(
        "--use-dumped-models",
        action="store_true",
        help="Load trained models from dumped_models/ (default).",
    )
    group.add_argument(
        "--use-saved-predictions",
        action="store_true",
        help="Plot the existing results/predictions/<model_type>/ files without loading or training models.",
    )
    return parser.parse_args(argv)


def main(argv=None) -> None:
    args = parse_args(argv)

    if args.use_saved_predictions:
        # Plot existing predictions without touching the models
        print("Using saved predictions from results/predictions/<model_type>/")
    else:
        ensure_results_file()
        # Load dumped models by default; --run-models forces a fresh fit
        failures = run_all_models(use_dumped_model=not args.run_models)
        if failures:
            print(f"\n{len(failures)} model(s) failed; plotting the models that succeeded.")

    # Generate both plot types for every saved prediction file
    try:
        outputs = generate_all_plots()
    except FileNotFoundError as exc:
        raise SystemExit(
            f"{exc}\nRun `python generate_plots.py` (dumped models) or "
            "`python generate_plots.py --run-models` first."
        ) from exc

    # Report where the PNGs were written
    print(f"\nWrote {len(outputs)} plots:")
    for output in outputs:
        print(f"  {output}")


if __name__ == "__main__":
    main()

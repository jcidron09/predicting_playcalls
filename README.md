# Predicting Play Calls

Predicts whether an NFL play will be a run or a pass using logistic regression and XGBoost models built from historical, league-average, and opponent-adjusted features.

## Setup

```bash
pip install -r requirements.txt
```

Tested with Python 3.14.7.

## Data

The raw play-by-play data is `data/pbp_raw.parquet` (~192 MB), which is tracked with **Git LFS**. After cloning, make sure Git LFS is installed and pull the actual file (otherwise you will only have the small pointer file):

```bash
git lfs install
git lfs pull
```

The models read `data/wrangled_df_adjusted.parquet`, which is committed to the repo. To regenerate it, run `wrangle_data_adjusted.ipynb`, set `RUN_DATA_WRANGLER = True` in `evaluator.ipynb`, or run `python evaluator.py --run-data-wrangler`. The wrangler re-downloads the source data and rewrites both `data/pbp_raw.parquet` and `data/prt_raw.parquet` (the latter is not tracked, since it can be rebuilt).

## Trained models

Each model script saves its fitted model to:

```
models/models_for_evaluations/dumped_models/{XGBoost,LogisticRegression}/<script>.joblib
```

`generate_plots.py` reuses these models by default. If a joblib is missing, that model is trained and saved automatically. Model scripts also accept `use_dumped_model=True` to load the dumped model instead of retraining.

Per-play predictions follow the same split under `results/predictions/{XGBoost,LogisticRegression}/`.

## Evaluator flags

`evaluator.ipynb` is controlled by three flags near the top:

| Flag | Default | What it does |
| --- | --- | --- |
| `RUN_DATA_WRANGLER` | `False` | Rebuilds `data/wrangled_df_adjusted.parquet` before anything else. Takes about 10 minutes. |
| `USE_DUMPED_RESULTS` | `False` | Loads `experiment_results.parquet` and saved predictions from `models/models_for_evaluations/dumped_models/` instead of training every model. Falls back to a full run if that folder has no model scripts or results. |
| `RESET_RESULTS` | `True` | Clears `results/experiment_results.parquet`, `results/predictions/`, and `results/plots/` before running. Ignored when `USE_DUMPED_RESULTS` is active. |

## Run everything

Open `evaluator.ipynb` and run all cells, or run `python evaluator.py`. With the default flags it will:

1. Reset `results/experiment_results.parquet` and clear old predictions/plots.
2. Train and evaluate all 22 model scripts under `models/models_for_evaluations/`.
3. Save per-play test predictions to `results/predictions/{XGBoost,LogisticRegression}/`.
4. Write `results/experiment_results.parquet` and `results/experiment_results.csv`.
5. Write `results/pass_rate_results.parquet` and `.csv`.
6. Generate calibration curves and confusion matrices in `results/plots/`.

The full run takes roughly 25-30 minutes. Setting `USE_DUMPED_RESULTS = True` (or passing `--use-dumped-results`) skips training and reloads a previous run instead.

To reuse a previous full run, copy that run's model scripts and `experiment_results.parquet` (plus its `predictions/` folder, if available) into `models/models_for_evaluations/dumped_models/`, then enable `USE_DUMPED_RESULTS`.

## Command line

`evaluator.py` mirrors `evaluator.ipynb`:

```bash
python evaluator.py                        # full run (resets results)
python evaluator.py --run-data-wrangler    # rebuild the parquet first
python evaluator.py --use-dumped-results   # reload a previous run
python evaluator.py --no-reset-results     # keep existing results
python evaluator.py --skip-plots           # skip calibration/confusion plots
```

## Plots

`generate_plots.py` loads trained models from `dumped_models/` by default:

```bash
python generate_plots.py                          # load dumped models, then plot
python generate_plots.py --run-models             # retrain every model, then plot
python generate_plots.py --use-saved-predictions  # plot existing predictions only
```

If a model has not been dumped yet, it is trained and saved automatically. The `--use-saved-predictions` option is fastest when `results/predictions/` is already populated.

## Notebooks and scripts

- `evaluator.ipynb` / `evaluator.py` - trains every model and regenerates all results. Controlled by the flags above.
- `generate_plots.py` - loads dumped models (or retrains) and writes calibration curves and confusion matrices.
- `plot_utils.py` - shared prediction-saving and plotting helpers.
- `evaluations.ipynb` - summarizes the current results.
- `wrangle_data_adjusted.ipynb` - rebuilds `data/wrangled_df_adjusted.parquet` from raw NFL data.
- `wipe_results.ipynb` - resets `results/experiment_results.parquet` to an empty table.

## __For clarity about how each individual model works, looking at the model_notebooks folder might be helpful. While these do save to the same place as evaluator, they are not what evaluator uses to run. It uses the .py files.__ 

## __If it is not clear, evaluator.py (or evaluator.ipynb if you prefer a jupyter notebook format) is the unified file to run.__ ##

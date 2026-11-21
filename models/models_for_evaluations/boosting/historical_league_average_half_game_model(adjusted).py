import sklearn as sk
import pandas as pd
import numpy as np
from pathlib import Path
import matplotlib.pyplot as plt
from sklearn.calibration import calibration_curve
import matplotlib.pyplot as plt
import xgboost as xgb
from sklearn.metrics import log_loss, brier_score_loss


# Runs the regression
# Performs the requisite calculations, and saves the model to evaluations
def run_model():
    ROOT = Path(__file__).resolve().parents[3]
    df = pd.read_parquet(ROOT / "data" / "wrangled_df_adjusted.parquet")

    df = df.drop(columns = ['game_half', 'game_seconds_remaining'])

    bulk_columns = [*df.columns[df.columns.str.startswith("historical_")].tolist(),
        *df.columns[df.columns.str.startswith("league_average_")].tolist(),
        *df.columns[df.columns.str.startswith("half_")].tolist(),
        *df.columns[df.columns.str.startswith("game_")].tolist(),
        *df.columns[df.columns.str.startswith("adjusted_historical_")].tolist(),
        *df.columns[df.columns.str.startswith("adjusted_league_average_")].tolist(),
        *df.columns[df.columns.str.startswith("adjusted_half_")].tolist(),
        *df.columns[df.columns.str.startswith("adjusted_game_")].tolist()
    ]

    # Shared by both models
    base_features = [
        "yardline_100",
        "score_differential",
        "posteam_timeouts_remaining",
        "defteam_timeouts_remaining",
        "is_second_half",
        "no_huddle",
        "goal_to_go",
        "two_minute_drill",
        "week",
        "half",
        "qtr",
        "division_game",
        "out_of_conference_game",
        "is_dome",
        "is_outdoors",
        "is_turf",
        "is_grass",
        "is_neutral",
        "is_home_team",
        "wind",
        *df.columns[df.columns.str.startswith("num_off_")].tolist(),
        *df.columns[df.columns.str.startswith("num_def_")].tolist(),
        *df.columns[df.columns.str.startswith("formation_")].tolist(),
        *df.columns[df.columns.str.startswith("weather_")].tolist(),
        *bulk_columns
    ]


    # Only the logistic model gets the clock flags
    clock_features = ["is_4_minute", "is_2_minute"]
    X_tree = df[base_features + ["down", "ydstogo"]]

    y = df["is_pass"]

    # 2017-2023 tunes the model, 2024 picks the tree count, 2025 is the untouched test season
    tune_mask = df['season'].between(2017, 2023)
    validation_mask = df['season'] == 2024
    test_mask = df['season'] == 2025

    # The final model is refit on 2017-2024 once the tree count is chosen
    train_mask = df['season'].between(2017, 2024)

    X_tree_tune = X_tree[tune_mask]
    X_tree_validation = X_tree[validation_mask]
    X_tree_test = X_tree[test_mask]
    X_tree_train = X_tree[train_mask]

    y_tune = y[tune_mask]
    y_validation = y[validation_mask]
    y_test = y[test_mask]
    y_train = y[train_mask]

    # Hyperparameters selected by logloss on the 2024 validation season
    tree_params = {
        "tree_method": "hist",
        "learning_rate": 0.02,
        "max_depth": 8,
        "min_child_weight": 5,
        "subsample": 0.8,
        "colsample_bytree": 0.8,
        "colsample_bylevel": 1.0,
        "reg_lambda": 1,
        "reg_alpha": 1,
        "gamma": 0.1,
        "eval_metric": "logloss",
        "n_jobs": -1,
    }

    # Find the best number of trees on the 2024 validation season
    search_tree = xgb.XGBClassifier(**tree_params, n_estimators=5000, early_stopping_rounds=200)
    search_tree.fit(X_tree_tune, y_tune, eval_set=[(X_tree_validation, y_validation)], verbose=False)

    # Refit on 2017-2024, scaling the tree count for the extra season of data
    best_iteration = search_tree.best_iteration + 1
    final_trees = int(best_iteration * 1.1)

    playcall_tree = xgb.XGBClassifier(**tree_params, n_estimators=final_trees)
    playcall_tree.fit(X_tree_train, y_train, verbose=False)

    probs = playcall_tree.predict_proba(X_tree_test)[:, 1]
    model_logloss = log_loss(y_test, probs)
    model_brier = brier_score_loss(y_test, probs)


    base_rate = y_train.mean()
    base_probs = np.full(len(y_test), base_rate)

    base_logloss = log_loss(y_test, base_probs)
    base_brier = brier_score_loss(y_test, base_probs)

    #probs columns
    p_play_type = np.where(y_test == 1, probs, 1 - probs)
    surprise = -np.log2(p_play_type)
    test_df = df[test_mask].copy()

    test_df['p_actual'] = p_play_type
    test_df['p_model'] = probs
    test_df['predicted_play'] = test_df['p_model'].map(lambda x: 'pass' if x >= 0.5 else 'run')

    correct = test_df['predicted_play'] == test_df['play_type']
    test_df['correct'] = test_df['predicted_play'] == test_df['play_type']
    test_df['surprise'] = surprise

    drive_summary_t = test_df.groupby(['nflverse_game_id', 'drive']).agg(
        posteam=('posteam', 'first'),
        n_plays=('surprise', 'size'),
        n_correct_plays=('correct', 'sum'),
        percent_correct=('correct', 'mean'),
    ).reset_index()

    drive_summary_t = drive_summary_t[drive_summary_t["n_plays"] > 3]

    model_name = 'baseline + historical + league average + half + game'
    model_type = 'XGBoost'
    features_used = 'base features + down/ydstogo + historical_ + league_average_ + half_ + game_'
    accuracy = round(test_df['correct'].mean() * 100, 2)
    best_drive_correct_count = drive_summary_t.sort_values('n_correct_plays', ascending= False)['n_correct_plays'].iloc[0]
    total_correct_plays = test_df['correct'].sum()

    experiment_results = pd.read_parquet(ROOT / "results" / "experiment_results.parquet").astype(object)


    new_result = {
        'model_name': model_name,
        'features_used': features_used,
        'model_type': model_type,
        'baseline_logloss': base_logloss,
        'model_logloss': model_logloss,
        'logloss_improvement': base_logloss - model_logloss,
        'baseline_brier': base_brier,
        'model_brier': model_brier,
        'brier_improvement': base_brier - model_brier,
        'accuracy' : accuracy,
        'best_drive_correct_count' : best_drive_correct_count,
        'total_correct_plays' : total_correct_plays
    }

    existing = (
        (experiment_results['model_name'] == new_result['model_name'])
        & (experiment_results['model_type'] == new_result['model_type'])
    )

    if existing.any():
        experiment_results.loc[existing] = list(new_result.values())
    else:
        experiment_results.loc[len(experiment_results)] = list(new_result.values())

    experiment_results.to_parquet(ROOT / "results" / "experiment_results.parquet", index=False)
    return correct

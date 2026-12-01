#Imports
import pandas as pd
import numpy as np
from pathlib import Path
from sklearn.preprocessing import StandardScaler
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from joblib import dump, load
from sklearn.metrics import log_loss, brier_score_loss


# Runs the regression
# Performs the requisite calculations, and saves the model to evaluations
def run_model(use_dumped_model=False):
    ROOT = Path(__file__).resolve().parents[3]
    #pull df
    df = pd.read_parquet(ROOT / "data" / "wrangled_df_adjusted.parquet")

    df = df.drop(columns = ['game_half', 'game_seconds_remaining'])
    #MODEL SPECIFIC
    bulk_columns = [*df.columns[df.columns.str.startswith("historical_")].tolist(),
        *df.columns[df.columns.str.startswith("league_average_")].tolist(),
        *df.columns[df.columns.str.startswith("half_")].tolist(),
        *df.columns[df.columns.str.startswith("game_")].tolist(),
        *df.columns[df.columns.str.startswith("adjusted_historical_")].tolist(),
        *df.columns[df.columns.str.startswith("adjusted_league_average_")].tolist(),
        *df.columns[df.columns.str.startswith("adjusted_half_")].tolist(),
        *df.columns[df.columns.str.startswith("adjusted_game_")].tolist()
    ]

    # Weather features produced by wrangle_data_adjusted.
    # The weather_* indicator columns are already in base_features through the
    # prefix filter; encode the categorical weather columns here.
    weather_numeric = [
        "is_indoor",
        "wind_mph",
        "wind_missing",
        "temperature",
        "temp_missing",
    ]
    weather_categorical = ["weather_type", "wind_tier"]
    weather_features = pd.concat(
        [
            df[weather_numeric],
            pd.get_dummies(
                df[weather_categorical],
                columns=weather_categorical,
                drop_first=True,
                dtype=int,
            ),
        ],
        axis=1,
    )

    #Features shared by all models 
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


    # weather_type is categorical and is one-hot encoded in weather_features
    model_base_features = [c for c in base_features if c != "weather_type"]

    # Only the logistic model gets the clock flags
    clock_features = ["is_4_minute", "is_2_minute"]

    X_logit = pd.get_dummies(
        df[model_base_features + clock_features + ["down", "distance_bucket"]],
        columns=["down", "distance_bucket"],
        drop_first=True,
        dtype=int,
    )
    X_logit = pd.concat([X_logit, weather_features], axis=1)

    #output
    y = df["is_pass"] 
    
    tune_mask = df['season'].between(2017, 2023)
    validation_mask = df['season'] == 2024
    test_mask = df['season'] == 2025

    train_mask = df['season'].between(2017, 2024)

    #Setting up tune, validation, train, test X's
    X_logit_tune = X_logit[tune_mask]
    X_logit_validation = X_logit[validation_mask]
    X_logit_test = X_logit[test_mask]
    X_logit_train = X_logit[train_mask]

    #Setting up tune, validation, train, test Y's
    y_tune = y[tune_mask]
    y_validation = y[validation_mask]
    y_test = y[test_mask]
    y_train = y[train_mask]

    #Similar Scales for logisitic regression
    continuous_features = ["yardline_100", "score_differential", "posteam_timeouts_remaining",
                          "defteam_timeouts_remaining", "wind", "wind_mph", "temperature", *bulk_columns]
    imputer = SimpleImputer(strategy="median", keep_empty_features=True)
    imputer.fit(X_logit_train[continuous_features])

    X_logit_train_scaled = X_logit_train.copy()
    X_logit_train_scaled[continuous_features] = imputer.transform(X_logit_train[continuous_features])

    X_logit_test_scaled = X_logit_test.copy()
    X_logit_test_scaled[continuous_features] = imputer.transform(X_logit_test[continuous_features])

    scaler = StandardScaler()
    scaler.fit(X_logit_train_scaled[continuous_features])

    X_logit_train_scaled[continuous_features] = scaler.transform(X_logit_train_scaled[continuous_features])
    X_logit_test_scaled[continuous_features] = scaler.transform(X_logit_test_scaled[continuous_features])

    #Dumps Model so it doesn't have to be trained from scratch every time
    current_file = Path(__file__).resolve()
    saved_model_name = f"{current_file.stem}.joblib"
    target_dir = current_file.parents[1] / "dumped_models" / "LogisticRegression"
    target_dir.mkdir(parents=True, exist_ok=True)
    model_path = target_dir / saved_model_name

    if use_dumped_model and model_path.exists():
        #Load the trained model instead of retraining
        lgr = load(model_path)
    else:
        # Weather values can be missing (flagged by wind_missing/temp_missing), and
        # logistic regression cannot handle NaNs, so impute before scaling.
        tune_imputer = SimpleImputer(strategy="median", keep_empty_features=True)
        tune_imputer.fit(X_logit_tune[continuous_features])

        X_logit_tune_scaled = X_logit_tune.copy()
        X_logit_tune_scaled[continuous_features] = tune_imputer.transform(X_logit_tune[continuous_features])

        X_logit_validation_scaled = X_logit_validation.copy()
        X_logit_validation_scaled[continuous_features] = tune_imputer.transform(X_logit_validation[continuous_features])

        tune_scaler = StandardScaler()
        tune_scaler.fit(X_logit_tune_scaled[continuous_features])

        X_logit_tune_scaled[continuous_features] = tune_scaler.transform(X_logit_tune_scaled[continuous_features])
        X_logit_validation_scaled[continuous_features] = tune_scaler.transform(X_logit_validation_scaled[continuous_features])

        best_C, best_loss = 1.0, float("inf")
        for C in np.logspace(-4, 2, 13):
            model = LogisticRegression(C=C, max_iter=100000)
            model.fit(X_logit_tune_scaled, y_tune)
            loss = log_loss(y_validation, model.predict_proba(X_logit_validation_scaled)[:, 1])
            if loss < best_loss:
                best_C, best_loss = C, loss

        #Final model to fit
        #Actually ftting the model
        lgr = LogisticRegression(C = best_C, max_iter=100000)
        lgr.fit(X_logit_train_scaled, y_train)
        #Dumps Model so it doesn't have to be trained from scratch every time
        dump(lgr, model_path)


    #Prediction Probablities and scores
    probs = lgr.predict_proba(X_logit_test_scaled)[:, 1]
    model_logloss = log_loss(y_test, probs)
    model_brier = brier_score_loss(y_test, probs)


    #Finding base model, probability, and scores
    base_rate = y_train.mean()
    base_probs = np.full(len(y_test), base_rate)

    base_logloss = log_loss(y_test, base_probs)
    base_brier = brier_score_loss(y_test, base_probs)

    #probs columns for final saving and testing
    #surprise uses -log2(p) to compute how "surprising" 
    # how unexpected the play-type was. [NOT USED ON FINAL]
    p_play_type = np.where(y_test == 1, probs, 1 - probs)
    surprise = -np.log2(p_play_type)
    #Creating test_df for aggregating later
    test_df = df[test_mask].copy()

    test_df['p_actual'] = p_play_type
    test_df['p_model'] = probs
    test_df['predicted_play'] = test_df['p_model'].map(lambda x: 'pass' if x >= 0.5 else 'run')

    correct = test_df['predicted_play'] == test_df['play_type']
    test_df['correct'] = test_df['predicted_play'] == test_df['play_type']
    test_df['surprise'] = surprise

    #Final df for saving analytics
    drive_summary_t = test_df.groupby(['nflverse_game_id', 'drive']).agg(
        posteam=('posteam', 'first'),
        n_plays=('surprise', 'size'),
        n_correct_plays=('correct', 'sum'),
        percent_correct=('correct', 'mean'),
    ).reset_index()

    drive_summary_t = drive_summary_t[drive_summary_t["n_plays"] > 3]

    #Variables to save the model
    model_name = 'baseline + historical + league average + half + game (adjusted)'
    model_type = 'Logistic Regression'
    features_used = 'base features + weather + clock_features + down/distance + historical_ + league_average_ + half_ + game_ + adjusted_historical_ + adjusted_league_average_ + adjusted_half_ + adjusted_game_'
    accuracy = round(test_df['correct'].mean() * 100, 2)
    accuracy = round(test_df['correct'].mean() * 100, 2)
    best_drive_correct_count = drive_summary_t.sort_values('n_correct_plays', ascending= False)['n_correct_plays'].iloc[0]
    total_correct_plays = test_df['correct'].sum()

    #Saving the model results
    #Getting the results
    experiment_results = pd.read_parquet(ROOT / "results" / "experiment_results.parquet").astype(object)


    #New instance to save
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

    #Does it already exist?
    existing = (
        (experiment_results['model_name'] == new_result['model_name'])
        & (experiment_results['model_type'] == new_result['model_type'])
    )

    if existing.any():
        experiment_results.loc[existing] = list(new_result.values())
    else:
        experiment_results.loc[len(experiment_results)] = list(new_result.values())

    #Save it to the correct place
    experiment_results.to_parquet(ROOT / "results" / "experiment_results.parquet", index=False)
    
    
    return {
        "correct": correct,
        "y_test": y_test,
        "probs": probs,
        "play_type": test_df["play_type"],
        "predicted_play": test_df["predicted_play"],
        "model_name": model_name,
        "model_type": model_type,
        "source_file": Path(__file__).stem,
    }

import numpy as np, pandas as pd, optuna, mlflow, joblib
from sklearn.model_selection import GroupKFold
from lightgbm import LGBMRegressor
from src.features import feature_cols
from src.metrics import rmse, nasa_score

train = pd.read_pickle("data/train_features.pkl")
test = pd.read_pickle("data/test_features.pkl")
cols = feature_cols(train)
X, y, groups = train[cols].values, train["RUL_capped"].values, train["unit"].values
gkf = GroupKFold(n_splits=5)

def objective(trial):
    params = dict(
        num_leaves=trial.suggest_int("num_leaves", 15, 127),
        learning_rate=trial.suggest_float("learning_rate", 0.01, 0.1, log=True),
        n_estimators=trial.suggest_int("n_estimators", 200, 500),
        min_child_samples=trial.suggest_int("min_child_samples", 10, 100),
        subsample=trial.suggest_float("subsample", 0.5, 1.0),
        colsample_bytree=trial.suggest_float("colsample_bytree", 0.5, 1.0),
        subsample_freq=1, random_state=42, verbose=-1,
    )
    scores = []
    for tr, va in gkf.split(X, y, groups):
        m = LGBMRegressor(**params).fit(X[tr], y[tr])
        scores.append(rmse(y[va], np.clip(m.predict(X[va]), 0, 125)))
    return np.mean(scores)

optuna.logging.set_verbosity(optuna.logging.WARNING)
study = optuna.create_study(direction="minimize", sampler=optuna.samplers.TPESampler(seed=42),
                            storage="sqlite:///optuna.db", study_name="lgbm", load_if_exists=True)
study.optimize(objective, n_trials=20, show_progress_bar=True)
print("best CV RMSE:", round(study.best_value, 3))
print("best params:", study.best_params)

# retrain on full train with best params
best = dict(study.best_params, subsample_freq=1, random_state=42, verbose=-1)
model = LGBMRegressor(**best).fit(X, y)
joblib.dump({"model": model, "cols": cols}, "src/model.pkl")

# single test evaluation
last = test.sort_values(["unit", "cycle"]).groupby("unit").tail(1).sort_values("unit")
y_true = pd.read_csv("data/RUL_FD001.txt", header=None)[0].clip(upper=125).values
p = np.clip(model.predict(last[cols].values), 0, 125)
t_rmse, t_score = rmse(y_true, p), nasa_score(y_true, p)
print("TEST rmse:", round(t_rmse, 2), "score:", round(t_score, 1))

mlflow.set_experiment("engine-rul")
with mlflow.start_run(run_name="lightgbm_tuned"):
    mlflow.log_params(best)
    mlflow.log_metric("cv_rmse", study.best_value)
    mlflow.log_metric("test_rmse", t_rmse)
    mlflow.log_metric("test_score", t_score)
    mlflow.log_artifact("src/model.pkl")
import numpy as np, pandas as pd, joblib, optuna, mlflow
from src.metrics import rmse, nasa_score

bundle = joblib.load("src/model.pkl")
model, cols = bundle["model"], bundle["cols"]

study = optuna.load_study(study_name="lgbm", storage="sqlite:///optuna.db")

test = pd.read_pickle("data/test_features.pkl")
last = test.sort_values(["unit", "cycle"]).groupby("unit").tail(1).sort_values("unit")
y_true = pd.read_csv("data/RUL_FD001.txt", header=None)[0].clip(upper=125).values
p = np.clip(model.predict(last[cols].values), 0, 125)

mlflow.set_experiment("engine-rul")
with mlflow.start_run(run_name="lightgbm_tuned"):
    mlflow.log_params(study.best_params)
    mlflow.log_metric("cv_rmse", study.best_value)
    mlflow.log_metric("test_rmse", rmse(y_true, p))
    mlflow.log_metric("test_score", nasa_score(y_true, p))
    mlflow.log_artifact("src/model.pkl")
print("logged", round(study.best_value, 3), round(rmse(y_true, p), 2))
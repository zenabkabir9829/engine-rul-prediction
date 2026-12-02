import numpy as np, pandas as pd, mlflow
from sklearn.model_selection import GroupKFold
from sklearn.linear_model import LinearRegression
from sklearn.ensemble import RandomForestRegressor
from xgboost import XGBRegressor
from lightgbm import LGBMRegressor
from src.features import feature_cols
from src.metrics import rmse, nasa_score

train = pd.read_pickle("data/train_features.pkl")
cols = feature_cols(train)
X, y, groups = train[cols].values, train["RUL_capped"].values, train["unit"].values

models = {
    "linear_regression": LinearRegression(),
    "random_forest": RandomForestRegressor(n_estimators=200, max_depth=12, n_jobs=-1, random_state=42),
    "xgboost": XGBRegressor(n_estimators=400, learning_rate=0.05, max_depth=6, subsample=0.8, colsample_bytree=0.8, random_state=42),
    "lightgbm": LGBMRegressor(n_estimators=400, learning_rate=0.05, num_leaves=31, subsample=0.8, colsample_bytree=0.8, random_state=42, verbose=-1),
}

gkf = GroupKFold(n_splits=5)
mlflow.set_experiment("engine-rul")
results = []

for name, model in models.items():
    rm, sc = [], []
    for tr, va in gkf.split(X, y, groups):
        model.fit(X[tr], y[tr])
        p = np.clip(model.predict(X[va]), 0, 125)
        rm.append(rmse(y[va], p)); sc.append(nasa_score(y[va], p))
    with mlflow.start_run(run_name=name):
        mlflow.log_params(model.get_params())
        mlflow.log_metric("cv_rmse", np.mean(rm))
        mlflow.log_metric("cv_score", np.mean(sc))
    results.append({"model": name, "cv_rmse": np.mean(rm), "cv_nasa_score": np.mean(sc)})
    print(name, round(np.mean(rm), 2), round(np.mean(sc), 1))

pd.DataFrame(results).to_csv("results_cv.csv", index=False)
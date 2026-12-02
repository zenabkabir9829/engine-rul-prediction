import numpy as np, pandas as pd
from sklearn.linear_model import LinearRegression
from sklearn.ensemble import RandomForestRegressor
from xgboost import XGBRegressor
from lightgbm import LGBMRegressor
from src.features import feature_cols
from src.metrics import rmse, nasa_score

train = pd.read_pickle("data/train_features.pkl")
test = pd.read_pickle("data/test_features.pkl")
cols = feature_cols(train)

# last row of each test engine, ordered by unit
last = test.sort_values(["unit", "cycle"]).groupby("unit").tail(1).sort_values("unit")
y_true = pd.read_csv("data/RUL_FD001.txt", header=None)[0].clip(upper=125).values
assert len(last) == len(y_true) == 100

models = {
    "linear_regression": LinearRegression(),
    "random_forest": RandomForestRegressor(n_estimators=200, max_depth=12, n_jobs=-1, random_state=42),
    "xgboost": XGBRegressor(n_estimators=400, learning_rate=0.05, max_depth=6, subsample=0.8, colsample_bytree=0.8, random_state=42),
    "lightgbm": LGBMRegressor(n_estimators=400, learning_rate=0.05, num_leaves=31, subsample=0.8, colsample_bytree=0.8, random_state=42, verbose=-1),
}

rows = []
for name, m in models.items():
    m.fit(train[cols].values, train["RUL_capped"].values)
    p = np.clip(m.predict(last[cols].values), 0, 125)
    rows.append({"model": name, "test_rmse": round(rmse(y_true, p), 2), "test_nasa_score": round(nasa_score(y_true, p), 1)})
    print(rows[-1])

pd.DataFrame(rows).to_csv("results_test.csv", index=False)
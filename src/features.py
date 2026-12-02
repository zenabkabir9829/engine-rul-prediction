import pandas as pd
from sklearn.preprocessing import MinMaxScaler

DROP = ["op3", "s1", "s5", "s10", "s16", "s18", "s19"]
SENSORS = [f"s{i}" for i in range(1, 22) if f"s{i}" not in DROP]  # 14 sensors

def fit_scaler(train):
    return MinMaxScaler().fit(train[SENSORS])

def scale(df, scaler):
    df = df.copy()
    df[SENSORS] = scaler.transform(df[SENSORS])
    return df

def make_features(df, windows=(5, 10, 30)):
    df = df.sort_values(["unit", "cycle"]).copy()
    g = df.groupby("unit")
    new = {}
    for w in windows:
        for s in SENSORS:
            new[f"{s}_mean{w}"] = g[s].transform(lambda x: x.rolling(w, min_periods=1).mean())
            new[f"{s}_std{w}"] = g[s].transform(lambda x: x.rolling(w, min_periods=1).std()).fillna(0)
    for s in SENSORS:
        base = g[s].transform(lambda x: x.iloc[:10].mean())
        new[f"{s}_delta"] = df[s] - base
    return pd.concat([df, pd.DataFrame(new, index=df.index)], axis=1)

def feature_cols(df):
    return [c for c in df.columns if c in SENSORS or "_mean" in c or "_std" in c or "_delta" in c]
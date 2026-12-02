import joblib
from src.data import load, add_rul
from src.features import fit_scaler, scale, make_features, feature_cols

train = add_rul(load("data/train_FD001.txt"))
test = load("data/test_FD001.txt")

scaler = fit_scaler(train)          # fit on train ONLY
joblib.dump(scaler, "src/scaler.pkl")

train_f = make_features(scale(train, scaler))
test_f = make_features(scale(test, scaler))

cols = feature_cols(train_f)
print("n features:", len(cols))
print("train:", train_f.shape, "test:", test_f.shape)
print(train_f[cols].isna().sum().sum(), "NaNs")

train_f.to_pickle("data/train_features.pkl")
test_f.to_pickle("data/test_features.pkl")
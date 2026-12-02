from src.data import load, add_rul
import pandas as pd

train = add_rul(load("data/train_FD001.txt"))
test = load("data/test_FD001.txt")
rul_test = pd.read_csv("data/RUL_FD001.txt", header=None, names=["RUL"])

print("train:", train.shape, "engines:", train["unit"].nunique())
print("test:", test.shape, "engines:", test["unit"].nunique())
print("rul_test:", rul_test.shape)
print(train[["unit", "cycle", "RUL", "RUL_capped"]].head())
print(train.groupby("unit")["cycle"].max().describe())
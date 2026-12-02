import pandas as pd

COLS = ["unit", "cycle", "op1", "op2", "op3"] + [f"s{i}" for i in range(1, 22)]

def load(path):
    return pd.read_csv(path, sep=r"\s+", header=None, names=COLS)

def add_rul(df, cap=125):
    max_cycle = df.groupby("unit")["cycle"].transform("max")
    df["RUL"] = max_cycle - df["cycle"]
    df["RUL_capped"] = df["RUL"].clip(upper=cap)
    return df
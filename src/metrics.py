import numpy as np

def rmse(y, p):
    return float(np.sqrt(np.mean((y - p) ** 2)))

def nasa_score(y, p):
    d = p - y
    return float(np.sum(np.where(d < 0, np.exp(-d / 13) - 1, np.exp(d / 10) - 1)))
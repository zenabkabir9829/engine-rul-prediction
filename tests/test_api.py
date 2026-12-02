import pandas as pd
from fastapi.testclient import TestClient
from app.api import app
from src.data import load
from src.features import SENSORS

client = TestClient(app)

def engine_payload(unit=1):
    df = load("data/test_FD001.txt")
    d = df[df.unit == unit].sort_values("cycle")
    return {"readings": [
        {"cycle": int(r.cycle), "sensors": {s: float(getattr(r, s)) for s in SENSORS}}
        for r in d.itertuples()
    ]}

def test_health():
    assert client.get("/health").json() == {"status": "ok"}

def test_predict_in_range():
    res = client.post("/predict", json=engine_payload(1))
    assert res.status_code == 200
    rul = res.json()["predicted_rul"]
    assert isinstance(rul, float) and 0 <= rul <= 125

def test_missing_sensor_rejected():
    res = client.post("/predict", json={"readings": [{"cycle": 1, "sensors": {"s2": 1.0}}]})
    assert res.status_code == 422
import joblib, numpy as np, pandas as pd
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel
from src.features import SENSORS, scale, make_features

app = FastAPI(title="Engine RUL API")

bundle = joblib.load("src/model.pkl")
model, cols = bundle["model"], bundle["cols"]
scaler = joblib.load("src/scaler.pkl")

class Reading(BaseModel):
    cycle: int
    sensors: dict[str, float]

class Request(BaseModel):
    readings: list[Reading]

@app.get("/health")
def health():
    return {"status": "ok"}

@app.post("/predict")
def predict(req: Request):
    if not req.readings:
        raise HTTPException(422, "send at least one reading")
    rows = []
    for r in req.readings:
        missing = [s for s in SENSORS if s not in r.sensors]
        if missing:
            raise HTTPException(422, f"missing sensors: {missing}")
        rows.append({"unit": 1, "cycle": r.cycle, **{s: r.sensors[s] for s in SENSORS}})
    df = pd.DataFrame(rows)
    feats = make_features(scale(df, scaler))
    pred = float(np.clip(model.predict(feats[cols].tail(1).values)[0], 0, 125))
    return {"predicted_rul": round(pred, 1), "maintenance_alert": pred < 30}
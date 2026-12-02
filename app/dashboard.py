import sys, os
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import joblib, numpy as np, pandas as pd, streamlit as st
from src.data import load
from src.features import scale, make_features, SENSORS

st.set_page_config(page_title="Engine RUL Predictor", layout="wide")

@st.cache_resource
def load_assets():
    bundle = joblib.load("src/model.pkl")
    return bundle["model"], bundle["cols"], joblib.load("src/scaler.pkl")

@st.cache_data
def load_data():
    test = load("app_data/test_FD001.txt")
    rul = pd.read_csv("app_data/RUL_FD001.txt", header=None)[0].values
    return test, rul

model, cols, scaler = load_assets()
test, rul_true = load_data()

st.title("Turbofan Engine RUL Predictor")
st.caption("NASA C-MAPSS FD001 | tuned LightGBM | predicts remaining useful life in cycles")

unit = st.sidebar.selectbox("Engine", sorted(test["unit"].unique()))
threshold = st.sidebar.slider("Alert threshold (cycles)", 10, 60, 30)

eng = test[test["unit"] == unit].sort_values("cycle")
feats = make_features(scale(eng, scaler))
pred = np.clip(model.predict(feats[cols].values), 0, 125)

last_cycle = int(eng["cycle"].max())
true_last = int(rul_true[unit - 1])
eng = eng.assign(
    **{"Predicted RUL": pred,
       "True RUL (capped 125)": np.clip(true_last + (last_cycle - eng["cycle"]), 0, 125)}
)
current = float(pred[-1])

c1, c2, c3 = st.columns(3)
c1.metric("Cycles observed", last_cycle)
c2.metric("Predicted RUL now", f"{current:.0f}")
c3.metric("True RUL now", min(true_last, 125))

if current < threshold:
    st.error(f"Maintenance needed soon: predicted RUL {current:.0f} < {threshold} cycles")
else:
    st.success(f"Healthy: predicted RUL {current:.0f} cycles")

st.subheader("Predicted vs true RUL over time")
st.line_chart(eng.set_index("cycle")[["Predicted RUL", "True RUL (capped 125)"]])

st.subheader("Sensor trends")
chosen = st.multiselect("Sensors", SENSORS, default=["s2", "s11", "s12"])
if chosen:
    st.line_chart(eng.set_index("cycle")[chosen])
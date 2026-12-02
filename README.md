---
title: Engine RUL Predictor
emoji: ✈️
colorFrom: blue
colorTo: green
sdk: docker
app_port: 7860
---
# Engine RUL Prediction (NASA C-MAPSS)

Predicts Remaining Useful Life (RUL) of turbofan engines from sensor data,
so maintenance can be scheduled before failure.

## Dataset
NASA C-MAPSS FD001: 100 train engines (20,631 rows), 100 test engines (13,096 rows).

## Approach
- RUL label = max cycle - current cycle, capped at 125
- Evaluated on the last row of each test engine

## Results
(to fill in)

## Live demo
(to fill in)
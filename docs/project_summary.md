# Project summary

This project forecasts North Atlantic sea-surface temperature and surface velocity fields from GLORYS12V reanalysis data using CNN, LSTM, and conditional diffusion models.

## Main tasks

1. **Temp → Temp:** predict temperature at `t + 7` from recent temperature fields.
2. **Vel → Vel:** predict horizontal velocity at `t + 7` from current velocity.
3. **Temp + Vel → Temp:** predict temperature at `t + 7` using temperature and velocity fields.

## Main finding

CNN models were the strongest deterministic baseline. They trained more stably than LSTMs and achieved lower RMSE across all three tasks. Velocity information modestly improved CNN temperature forecasts, consistent with horizontal advection carrying useful short-term predictive information.

The diffusion model produced visually plausible fields but underperformed deterministic models by RMSE. Its main value is as a possible future direction for probabilistic forecasting and uncertainty-aware ensemble generation.

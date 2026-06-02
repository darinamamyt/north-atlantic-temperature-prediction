# North Atlantic Ocean Surface Temperature Prediction

Deep-learning project for 7-day forecasting of North Atlantic sea-surface temperature and surface velocity fields from GLORYS12 ocean reanalysis data.

The project compares three model families:

- **CNN** fully convolutional deterministic forecaster
- **LSTM** pixel-token sequence forecaster
- **Conditional diffusion model** with a UNet2D denoiser and DDPM sampling

The main forecasting tasks are:

1. **Temp → Temp**: predict sea-surface temperature 7 days ahead from recent temperature fields.
2. **Vel → Vel**: predict future horizontal surface velocity from current velocity.
3. **Temp + Vel → Temp**: predict future temperature using temperature and velocity information.

## Project motivation

Short-term sea-surface temperature forecasts are useful for navigation, marine ecosystem monitoring, marine heatwave detection, and climate applications. Numerical ocean models are accurate but computationally expensive, so this project explores whether compact deep-learning models can learn local North Atlantic surface dynamics directly from GLORYS reanalysis fields.

## Data

The project uses **GLORYS12V global ocean reanalysis** from Copernicus Marine Service. The original data are not included in this repository because the raw NetCDF files are large.

Expected variables:

- `thetao`: sea-surface temperature
- `uo`: surface zonal velocity
- `vo`: surface meridional velocity
- static land/ocean mask
- day-of-year sinusoidal features for diffusion conditioning

The report describes a North Atlantic patch extracted from GLORYS12V over **2014–2024**, with daily fields, z-score normalization, a static union land mask, and chronological train/validation/test split.

## Repository structure

```text
north-atlantic-ocean-temperature-prediction/
├── README.md
├── requirements.txt
├── environment.yml
├── .gitignore
├── data/
│   ├── raw/
│   ├── processed/
│   └── README.md
├── notebooks/
│   ├── 01_cnn_lstm_ocean_forecasting.ipynb
│   └── 02_conditional_diffusion_forecasting.ipynb
├── src/
│   └── notebook_code/
│       ├── 01_cnn_lstm_ocean_forecasting.py
│       └── 02_conditional_diffusion_forecasting.py
├── reports/
│   └── north_atlantic_ocean_temperature_prediction_report.pdf
├── slides/
│   ├── final_presentation_slides.pdf
│   └── final_presentation_slides.pptx
├── results/
│   ├── test_set_metrics.csv
│   ├── validation_metrics_from_slides.csv
│   ├── hyperparameter_summary.csv
│   └── hyperparameter_search.xlsx
└── docs/
    └── project_summary.md
```

## Key results

### Test-set RMSE from final report

| Model | Task | Normalized RMSE | Denormalized RMSE |
|---|---:|---:|---:|
| CNN | Temp → Temp | 0.6560 | 0.9602 °C |
| CNN | Vel → Vel | 2.0288 | 0.2502 m/s |
| CNN | Temp + Vel → Temp | 0.6296 | 0.9215 °C |
| LSTM | Temp → Temp | 0.6685 | 0.9784 °C |
| LSTM | Vel → Vel | 2.1936 | 0.2705 m/s |
| LSTM | Temp + Vel → Temp | 0.6700 | 0.9807 °C |
| Diffusion | Temp → Temp | 4.7905 | — |
| Diffusion | Vel → Vel | 3.0574 | — |
| Diffusion | Temp + Vel → Temp | 4.02 | — |

### Validation results from presentation

| Model | Task | Best validation RMSE |
|---|---:|---:|
| CNN | Temp → Temp | 0.1804 |
| CNN | Vel → Vel | 0.8651 |
| CNN | Temp + Vel → Temp | 0.1743 |
| LSTM | Temp → Temp | 0.1969 |
| LSTM | Vel → Vel | 1.1540 |
| LSTM | Temp + Vel → Temp | 0.2087 |
| Diffusion | Temp → Temp | 0.632 |

Overall, the CNN was the most stable and accurate model in this project. Adding velocity information gave a modest improvement for temperature forecasting, suggesting that surface currents contain useful short-term advective information. The diffusion model was harder to train and worse by RMSE, but it provides a generative route toward probabilistic forecast ensembles.

## Methods

### CNN

A lightweight fully convolutional network preserves spatial resolution and predicts gridded output fields directly. It uses 3×3 convolutions, ReLU activations, masked MSE over ocean points, and early stopping.

### LSTM

The LSTM model flattens each H×W spatial grid into a sequence of pixel tokens, processes the sequence with a stacked LSTM, applies a linear projection at each token, and reshapes back to the original spatial grid.

### Conditional diffusion model

The diffusion model uses a UNet2D noise predictor from the Hugging Face `diffusers` library. It conditions on recent physical fields and seasonal encodings, trains with masked noise-prediction MSE, and samples future fields through reverse denoising.

## How to run

Install dependencies:

```bash
pip install -r requirements.txt
```

Open the notebooks:

```bash
jupyter lab notebooks/
```

Because the GLORYS NetCDF data are not included, update the data paths in the notebooks to point to your local downloaded GLORYS files.



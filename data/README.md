# Data

Raw GLORYS12V NetCDF data are not included in this repository because the files are large.

Expected local data inputs:

- sea-surface temperature (`thetao`)
- surface horizontal velocity (`uo`, `vo`)
- daily timestamps from the GLORYS12V reanalysis
- land/ocean mask or NaN mask from the gridded variables

Place raw NetCDF files in `data/raw/` and processed tensors/arrays in `data/processed/`.

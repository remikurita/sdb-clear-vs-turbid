# Machine-learning satellite bathymetry in clear and turbid water: Caicos Bank and Winyah Bay

Code for the GEOL 599 final report *Testing the Optical Limits of Machine-Learning Satellite Bathymetry in Clear and Turbid Coastal Waters* (R. Kurita, University of South Carolina, 2026).

Depth is predicted from Sentinel-2 surface reflectance (ACOLITE, Dark Spectrum Fitting) with XGBoost. Labels are ICESat-2 ATL24 bathymetry on the clear Caicos Bank and hydrographic and lidar surveys (NOAA S060, NOAA NGS 2019-20 lidar, North Inlet creek surveys, USGS CoNED) in turbid Winyah Bay, South Carolina. Models are tested on held-out spatial groups (ICESat-2 tracks in Caicos, 500 m blocks in Winyah Bay).

## Repository layout

| Folder | Contents |
| --- | --- |
| `Caicos_workflow.ipynb` | **Full Caicos pipeline in one notebook** (steps 1-5 below, in order) |
| `Winyah_workflow.ipynb` | **Full Winyah Bay pipeline in one notebook** (steps 1-7 below, in order) |
| `caicos/` | Caicos pipeline, run in number order (final two-date model) |
| `winyah/` | Winyah Bay pipeline, run in number order (final v5 model) |
| `analysis/` | Baselines, optical depth limit, turbidity analysis, feature importance and report figures |
| `figures/` | Figures produced by `analysis/03_report_figures.ipynb` |

## Run order

ACOLITE atmospheric correction of the Sentinel-2 L1C scenes is run first, outside these files.

**Caicos Bank**
1. `1_atl24_access_ICESat2_download.ipynb` - ICESat-2 ATL24 labels via SlideRule
2. `2_03c_acolite_mosaic_buffered.ipynb` - ACOLITE mosaic, water mask (NDWI > -0.1, B11 < 0.0215)
3. `3_04b_model_features_multidate.ipynb` - 11 spectral features per pixel and date
4. `4_fix3_step1_05b_mindepth020.py` - match ICESat-2 labels to pixels (confidence > 0.6, depth >= 0.2 m)
5. `5_fix3_step2_06c_mindepth020.py` - XGBoost + Optuna, held-out tracks RGT 827 and 1330, shallow-pixel weighting

**Winyah Bay**
1. `1_atl24_access_ICESat2_download.ipynb` - ICESat-2 ATL24 (quality control only, not used as labels)
2. `2_03w_v5_acolite_mosaic.ipynb` - ACOLITE mosaic for 3 dates
3. `3_04w_v5_model_features.ipynb` - 11 spectral features
4. `4_05s_v5_soundings_prep_datums.ipynb` - surveys to the 10 m grid and EGM2008 (VDatum offsets)
5. `5_05w_v5_match_labels_blocks.ipynb` - match labels, 500 m blocks
6. `6_06w_v5_XGBoost.ipynb` - XGBoost + Optuna, 20% of blocks held out, max 100,000 rows per source
7. `7_merge_dates_v5_median.py` - per-pixel median of the 3 dates

**Analysis**
1. `01_baselines_depthlimit_importance.py` - null, Stumpf, Random Forest and XGBoost on identical rows; random vs grouped split; RMSE by depth bin; permutation importance
2. `02_turbidity_acolite.py` - ACOLITE Dogliotti (2015) turbidity at each out-of-fold Winyah pixel; error by depth and turbidity tercile
3. `03_report_figures.ipynb` - all report figures

## Environment

Python 3.11 (Miniforge). Create the environment with

```
conda env create -f environment.yml
conda activate xgboost
```

## Data

Raw data are not included because of their size. Sources:

- Sentinel-2 MSI Level-1C: Copernicus Data Space Ecosystem
- ICESat-2 ATL24: NASA NSIDC DAAC, accessed through SlideRule
- NOAA hydrographic survey S060 and NGS 2019-20 topobathymetric lidar (NOAA InPort 66714): NOAA
- USGS CoNED topobathymetric model of the Carolinas (NOAA InPort 67013): USGS
- North Inlet creek surveys (Debord, Old Man, Town, North Jones and South Jones creeks): provided by Dr. Scott White, University of South Carolina (not public)

## Notes

- The numbered files in `caicos/`, `winyah/` and `analysis/` still have their paths at the top of each file (`C:\Users\RKURITA\...`); edit those before running them on their own.
- Notebooks are saved with their outputs so results can be read without rerunning.

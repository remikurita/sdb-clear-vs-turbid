# Machine-learning satellite bathymetry in clear and turbid water: Caicos Bank and Winyah Bay

Description: depth is predicted from Sentinel-2 surface reflectance (ACOLITE, Dark Spectrum Fitting) with XGBoost. Labels are ICESat-2 ATL24 bathymetry on the clear Caicos Bank and hydrographic and lidar surveys (NOAA S060, NOAA NGS 2019-20 lidar, North Inlet creek surveys, USGS CoNED) in turbid Winyah Bay, South Carolina. Models are tested on held-out spatial groups (ICESat-2 tracks in Caicos, 500 m blocks in Winyah Bay).

## Repository layout
| `Caicos_workflow.ipynb` | **Full Caicos pipeline for XGBoost SDB ML** |
| `Winyah_workflow.ipynb` | **Full Winyah Bay pipeline for XGBoost SDB ML** |
| `analysis/` | Baselines, optical depth limit, turbidity analysis, feature importance and report figures |
| `figures/` | Figures produced by `analysis/03_report_figures.ipynb` |

## On Contents and Running the Code
ACOLITE atmospheric correction of the Sentinel-2 L1C scenes is run first, outside these files. 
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

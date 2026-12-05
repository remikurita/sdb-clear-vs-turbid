# Turbidity and error at matched depth (Winyah Bay)
#
# This script tests whether error increases with turbidity, using ACOLITE's own turbidity products:
#  1. mosaics TUR_Dogliotti2015, TUR_Nechad2016 and SPM_Nechad2016 from the ACOLITE L2W files onto the model grid, one per date
#  2. looks up turbidity at every out-of-fold pixel of the final Winyah model, on that pixel's own image date
#  3. reports median |error| by depth bin and turbidity tercile, and the Spearman correlation within each depth bin
# Nothing existing is overwritten.
# Run in Miniforge:
#   conda activate xgboost
#   python 02_turbidity_acolite.py

# ===== IMPORTS =====
import os
import re
import glob
import numpy as np
import pandas as pd
import xarray as xr
import rioxarray  # noqa: F401  (registers .rio)
import rasterio
from rasterio.enums import Resampling
from pyproj import CRS, Transformer
from scipy.stats import spearmanr
import matplotlib
matplotlib.use('Agg')          # the script only saves figures, it does not open windows
import matplotlib.pyplot as plt

# ===== INPUTS: edit the paths in this block only =====
L2W_ROOTS = [r"C:\Users\RKURITA\Desktop\Winyah_Sentinel_ACOLITE_corrected",
             r"C:\Users\RKURITA\Desktop\WinyahBay\Sentinel_Raw_and_Processed\Winyah_Sentinel_ACOLITE_corrected"]
GRID_DIR = r"C:\Users\RKURITA\Desktop\WinyahBay\Winyah_Outputs\Step3_Acolite_v5"          # model grid (water-mask tifs from the mosaic step)
OOF_CSV  = r"C:\Users\RKURITA\Desktop\WinyahBay\Winyah_Outputs\Step6_bathymetry_v5\oof_predictions.csv"   # final Winyah model
OUT      = r"C:\Users\RKURITA\Desktop\presentation_figs_v2\turbidity_acolite"
DATES    = ['20231017', '20240921', '20250325']
PRODUCTS = {'tur_dogliotti': r'^TUR_Dogliotti', 'tur_nechad': r'^TUR_Nechad', 'spm_nechad': r'^SPM_Nechad'}
MAIN     = 'tur_dogliotti'                                  # product used for the terciles
os.makedirs(OUT, exist_ok=True)

# ---------- L2W files per date (first root that has them) ----------
files = {}
for root in L2W_ROOTS:
    for f in glob.glob(os.path.join(root, '**', '*L2W*.nc'), recursive=True):
        m = re.search(r'(\d{4})_(\d{2})_(\d{2})', os.path.basename(f)); t = re.search(r'_(T\d{2}[A-Z]{3})', os.path.basename(f))
        if m and t:
            d = ''.join(m.groups())
            if d in DATES: files.setdefault(d, {}).setdefault(t.group(1), f)
for d in DATES: print(d, '->', list(files.get(d, {}).values()) or 'NO L2W FILES FOUND')

def open_acolite(path):
    ds = xr.open_dataset(path)
    if 'x' not in ds.coords and {'xrange', 'yrange', 'pixel_size'} <= set(ds.attrs):
        x0, y0 = ds.attrs['xrange'][0], ds.attrs['yrange'][0]; px, py = ds.attrs['pixel_size']
        ds = ds.assign_coords(x=x0 + px * (np.arange(ds.sizes['x']) + 0.5), y=y0 + py * (np.arange(ds.sizes['y']) + 0.5))
    return ds

def native_crs(ds, tile):
    for k in ('proj4_string', 'proj4', 'projection'):
        if k in ds.attrs:
            try: return CRS.from_user_input(ds.attrs[k])
            except Exception: pass
    return CRS.from_epsg(32600 + int(tile[1:3]))

def find_var(ds, pattern):
    v = [n for n in ds.data_vars if re.match(pattern, n, re.I)]
    if not v: raise KeyError(f'{pattern} not in {list(ds.data_vars)[:30]}')
    return sorted(v, key=lambda n: ('665' not in n, n))[0]                    # prefer the 665 nm version

# ---------- grid + mosaics ----------
for d in DATES:
    with rasterio.open(os.path.join(GRID_DIR, f'S2_{d}_automask.tif')) as g:
        H, W, TF, DST = g.height, g.width, g.transform, CRS.from_user_input(g.crs)
        prof = g.profile.copy()
    xs = TF.c + TF.a * (np.arange(W) + 0.5); ys = TF.f + TF.e * (np.arange(H) + 0.5)
    template = xr.DataArray(np.zeros((H, W), 'float32'), coords={'y': ys, 'x': xs}, dims=('y', 'x')).rio.write_crs(DST).rio.write_transform(TF)
    for prod, pat in PRODUCTS.items():
        outp = os.path.join(OUT, f'S2_{d}_{prod}.tif')
        if os.path.exists(outp): continue
        acc = np.zeros((H, W)); cnt = np.zeros((H, W))
        for tile, f in files.get(d, {}).items():
            ds = open_acolite(f); src = native_crs(ds, tile)
            tr = Transformer.from_crs(DST, src, always_xy=True)
            bx, by = tr.transform([xs[0], xs[-1], xs[0], xs[-1]], [ys[0], ys[0], ys[-1], ys[-1]])
            var = find_var(ds, pat); da = ds[var]
            ysl = slice(max(by) + 1000, min(by) - 1000) if da.y.values[0] > da.y.values[-1] else slice(min(by) - 1000, max(by) + 1000)
            da = da.sel(x=slice(min(bx) - 1000, max(bx) + 1000), y=ysl)
            if da.size == 0: continue
            da = da.load().astype('float32'); da = da.where(np.isfinite(da) & (da >= 0) & (da < 5000))
            arr = da.rio.write_crs(src).rio.write_nodata(np.nan).rio.reproject_match(template, resampling=Resampling.nearest, nodata=np.nan).values
            ok = np.isfinite(arr); acc[ok] += arr[ok]; cnt[ok] += 1
            print(f'  {d} {tile} {var}: {ok.sum():,} px on grid')
        prof.update(dtype='float32', nodata=np.nan, count=1, compress='lzw')
        with rasterio.open(outp, 'w', **prof) as o: o.write(np.where(cnt > 0, acc / np.maximum(cnt, 1), np.nan).astype('float32'), 1)

# ---------- sample at the out-of-fold pixels ----------
oof = pd.read_csv(OOF_CSV, dtype={'scene_id': str}).dropna(subset=['depth_m', 'pred'])
oof['date'] = oof.scene_id.str.extract(r'(\d{8})')[0]
for prod in PRODUCTS:
    oof[prod] = np.nan
    for d in DATES:
        with rasterio.open(os.path.join(OUT, f'S2_{d}_{prod}.tif')) as s: a = s.read(1)
        i = oof.date == d
        oof.loc[i, prod] = a[oof.loc[i, 'pix_row'].astype(int).values, oof.loc[i, 'pix_col'].astype(int).values]
o = oof.dropna(subset=[MAIN]).copy()
print(f'\nOut-of-fold pixels with ACOLITE turbidity: {len(o):,} of {len(oof):,}')
o['abs_err'] = (o.pred - o.depth_m).abs()
o['depth_bin'] = pd.cut(o.depth_m, [0, 1, 2, 4, 6, 10, 20], right=False)
o['turbidity'] = pd.qcut(o[MAIN], 3, labels=['low', 'medium', 'high'])
thr = o[MAIN].quantile([1 / 3, 2 / 3]).values
print(f'Dogliotti turbidity terciles (FNU): low < {thr[0]:.1f} <= medium < {thr[1]:.1f} <= high  | median {o[MAIN].median():.1f} FNU')
print('Spearman correlation between the ACOLITE products:')
print(o[list(PRODUCTS)].corr(method='spearman').round(2).to_string())

h2 = o.groupby(['depth_bin', 'turbidity'], observed=False).abs_err.agg(['median', 'size']).unstack()
print('\nMedian |error| (m) by depth bin x turbidity tercile'); print(h2.round(2).to_string())
h2.round(3).to_csv(os.path.join(OUT, 'H2_error_vs_dogliotti_terciles.csv'))

rows = []
for b, g in o.groupby('depth_bin', observed=True):
    if len(g) < 50: continue
    r, p = spearmanr(g[MAIN], g.abs_err)
    rows.append(dict(depth_bin=str(b), N=len(g), median_FNU=round(g[MAIN].median(), 1), spearman_r=round(r, 3), p=p))
sp = pd.DataFrame(rows); sp.to_csv(os.path.join(OUT, 'H2_spearman_within_depth_bin.csv'), index=False)
print('\nWithin each depth bin: Spearman r between Dogliotti turbidity and |error| (positive = more turbid, more error)')
print(sp.to_string(index=False))

# ---------- figure ----------
BG, INK, MUTE, GRID = '#F5F2EA', '#1B2B3A', '#5B6670', '#DCD6C8'
plt.rcParams.update({'font.size': 15, 'figure.facecolor': BG, 'axes.facecolor': BG, 'savefig.facecolor': BG, 'axes.spines.top': False, 'axes.spines.right': False})
med = h2['median']; lab = ['0–1', '1–2', '2–4', '4–6', '6–10', '10–20']
fig, ax = plt.subplots(figsize=(10, 5.6))
for t, col, mk in zip(['low', 'medium', 'high'], ['#E9B48C', '#C8692A', '#6E3510'], ['o', 's', '^']):
    ax.plot(range(len(med)), med[t].astype(float).values, '-' + mk, color=col, lw=2.2, ms=8)
    ax.text(len(med) - 1 + 0.12, float(med[t].iloc[-1]), f'{t} turbidity', color=INK, va='center')
ax.set_xticks(range(len(med))); ax.set_xticklabels([l + ' m' for l in lab]); ax.set_xlim(-0.3, len(med) + 0.4)
ax.set_xlabel('True depth'); ax.set_ylabel('Median |error| (m)'); ax.grid(axis='y', color=GRID)
ax.set_title(f'Winyah: error vs ACOLITE turbidity (Dogliotti 2015; terciles {thr[0]:.0f} / {thr[1]:.0f} FNU)', loc='left', fontsize=15, color=INK)
fig.tight_layout(); fig.savefig(os.path.join(OUT, 'fig_H2_dogliotti.png'), dpi=200)
print(f'\nSaved tifs, CSVs and fig_H2_dogliotti.png to {OUT}')

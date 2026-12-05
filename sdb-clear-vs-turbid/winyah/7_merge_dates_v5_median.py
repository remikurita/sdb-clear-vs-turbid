"""Merge per-date bathymetry maps from 06w into (1) a per-pixel MEDIAN across dates and (2) a fixed-priority map.
Run:  python merge_dates.py      (in the xgboost env)"""
import os, numpy as np, rasterio
from rasterio.windows import Window

DIR      = r"C:\Users\RKURITA\Desktop\WinyahBay\Winyah_Outputs\Step6_bathymetry_v5"
DATES    = ['20231017', '20240921', '20250325']        # priority order for the fixed-priority map (best/clearest first)
SUFFIX   = '_bathymetry.tif'                           # '_bathymetry_noswir.tif' for the clouds-kept version
ROWS     = 512

srcs = [rasterio.open(os.path.join(DIR, f'S2_{d}{SUFFIX}')) for d in DATES]
prof = srcs[0].profile.copy(); prof.update(dtype='float32', nodata=np.nan, compress='lzw', tiled=True, blockxsize=256, blockysize=256, BIGTIFF='IF_SAFER')
H, W = srcs[0].height, srcs[0].width
out_med = os.path.join(DIR, 'bathymetry_median_dates.tif')
out_cnt = os.path.join(DIR, 'bathymetry_median_ndates.tif')
out_pri = os.path.join(DIR, 'bathymetry_priority_' + '_'.join(DATES) + '.tif')
spread = []
with rasterio.open(out_med, 'w', **prof) as dm, rasterio.open(out_pri, 'w', **prof) as dp, \
     rasterio.open(out_cnt, 'w', **{**prof, 'dtype': 'uint8', 'nodata': 0}) as dc:
    for r0 in range(0, H, ROWS):
        win = Window(0, r0, W, min(ROWS, H - r0))
        a = np.stack([s.read(1, window=win) for s in srcs])          # (dates, rows, cols)
        n = np.isfinite(a).sum(0)
        with np.errstate(all='ignore'):
            med = np.nanmedian(a, axis=0).astype('float32')
            if (n >= 2).any(): spread.append((np.nanmax(a, 0) - np.nanmin(a, 0))[n >= 2])
        pri = np.full(a.shape[1:], np.nan, 'float32')
        for layer in a:
            take = np.isnan(pri) & np.isfinite(layer); pri[take] = layer[take]
        dm.write(med, 1, window=win); dp.write(pri, 1, window=win); dc.write(n.astype('uint8'), 1, window=win)
for s in srcs: s.close()
sp = np.concatenate(spread)
print('Saved', out_med); print('Saved', out_pri); print('Saved', out_cnt, '(how many dates each pixel had)')
print(f'Spread between dates (max - min) where >= 2 dates: median {np.median(sp):.2f} m, 90th pct {np.percentile(sp, 90):.2f} m')

# Fix 3, step 1 of 3: 05b with ICESat-2 minimum depth 0.2 m (was 0.5). New output folder; nothing overwritten.
import matplotlib
matplotlib.use('Agg')

# Cell 1 — imports
import os, re, glob
import numpy as np
import pandas as pd
import geopandas as gpd
import rasterio
from rasterio.transform import rowcol
from rasterio.windows import Window
from pyproj import Transformer
import matplotlib.pyplot as plt
print('imports ok')

# Cell 2 — CONFIGURE PATHS HERE
ICESAT_CSV = [r"C:\Users\RKURITA\Desktop\Caicos_REMI\Atl24_data_pull_from_notebook\Caicos_Platform.csv"]   # one or more SlideRule ATL24 CSVs 
SHAPEFILE  = r"C:\Users\RKURITA\Desktop\Caicos_REMI\Caicos_AOI_sf\Caicos_Platform\Caicos_Platform_.shp"        # whole-bank AOI
FEAT_DIR   = r"C:\Users\RKURITA\Desktop\Platform_Outputs\Step4_model_features_bank"                         # OUT_DIR of 04b
MASK_DIR   = r"C:\Users\RKURITA\Desktop\Platform_Outputs\Step3_Acolite_bank"                                # OUT_DIR of 03b
OUT_DIR    = r"C:\Users\RKURITA\Desktop\Platform_Outputs\Step5_matched_bank_mindepth020"

DATES      = None        # None = every S2_<date>_features.tif in FEAT_DIR
PAIRING    = 'all'       # FIX 3: 'all' = same as the original training table (pixels seen by both dates kept for both)   # 'nearest' = each photon -> closest-in-time date with water there
                         # 'all'     = each photon -> every date with water there (duplicates! group CV by overpass)

# --- Quality / depth filters (same as 05) ---
MIN_DEPTH  = 0.2          # FIX 3: was 0.5 -> lagoon photons (~0.4 m) were thrown out
MAX_DEPTH  = 25.0
MIN_CONF   = 0.6         # keep confidence > this (strict, as in 05)
BATH_CLASS = 40
MAX_PIX_STD = 1.0        # drop pixels whose photons disagree by more than this (m), as in 05
STRIP_ROWS = 512         # raster rows read at a time

FEATURE_NAMES = ['blue','green','red','rededge','nir','ndwi','stumpf',
                 'ln_blue_green','ln_blue_red','ln_green_red','ln_blue_nir']

os.makedirs(OUT_DIR, exist_ok=True)
feat_files = sorted(glob.glob(os.path.join(FEAT_DIR, 'S2_*_features.tif')))
found = [re.search(r'S2_(\w+?)_features\.tif', os.path.basename(p)).group(1) for p in feat_files]
DATES = DATES or found
print('Dates:', DATES)

# Cell 3 — load CSV(s), parse geometry, filter
paths = [p for pat in ICESAT_CSV for p in sorted(glob.glob(pat))]
if not paths:
    raise FileNotFoundError(f'No ICESat-2 CSVs match {ICESAT_CSV}')
def parse_time(t):
    # SlideRule exports time as ISO text or as an integer epoch (ns, us, ms or s) — handle all
    if pd.api.types.is_numeric_dtype(t):
        m = np.nanmedian(np.abs(t.values.astype('float64')))
        unit = 'ns' if m > 1e17 else 'us' if m > 1e14 else 'ms' if m > 1e11 else 's'
        return pd.to_datetime(t, unit=unit)
    return pd.to_datetime(t, format='mixed')

WANT = {'geometry','ortho_h','confidence','class_ph','time_ns','time','rgt','cycle','spot','gt','lat','lon'}
parts = []
for p in paths:
    cols = [c for c in pd.read_csv(p, nrows=0).columns if c in WANT]
    d = pd.read_csv(p, usecols=cols); d['source_csv'] = os.path.basename(p)
    tc = 'time_ns' if 'time_ns' in d.columns else ('time' if 'time' in d.columns else None)
    if tc is None:
        raise KeyError(f'{os.path.basename(p)}: no time_ns/time column — needed to pair photons with image dates.')
    d['overpass_time'] = parse_time(d[tc]); parts.append(d)
    print(f'{os.path.basename(p)}: {len(d):,} rows')
df_raw = pd.concat(parts, ignore_index=True)

if 'lon' not in df_raw.columns:              # fast WKT parse: "POINT (lon lat)"
    xy = df_raw['geometry'].str.extract(r'POINT\s*Z?\s*\(\s*([-\d\.eE]+)\s+([-\d\.eE]+)')
    df_raw['lon'], df_raw['lat'] = xy[0].astype(float), xy[1].astype(float)
df_raw['depth_m'] = -df_raw['ortho_h']

df_raw['overpass_time'] = pd.to_datetime(df_raw['overpass_time'], utc=True).dt.tz_localize(None)
df_raw['overpass_date'] = df_raw['overpass_time'].dt.normalize()
for c in ('rgt', 'cycle'):
    if c not in df_raw.columns: df_raw[c] = -1
df_raw['overpass'] = df_raw['rgt'].astype(int).astype(str) + '_' + df_raw['cycle'].astype(int).astype(str)

n0 = len(df_raw)
df = df_raw[df_raw['class_ph'] == BATH_CLASS]
print(f'Bathymetric photons: {len(df):,}  (removed {n0-len(df):,})')
n1 = len(df); df = df[(df.depth_m >= MIN_DEPTH) & (df.depth_m <= MAX_DEPTH)]
print(f'After depth [{MIN_DEPTH}–{MAX_DEPTH} m]: {len(df):,}  (removed {n1-len(df):,})')
n2 = len(df); df = df[df['confidence'] > MIN_CONF]
print(f'After conf > {MIN_CONF}: {len(df):,}  (removed {n2-len(df):,})')
n3 = len(df)
aoi = gpd.read_file(SHAPEFILE).to_crs('EPSG:4326')
pts = gpd.GeoDataFrame(df, geometry=gpd.points_from_xy(df.lon, df.lat), crs='EPSG:4326')
df = pd.DataFrame(gpd.sjoin(pts, aoi[['geometry']], how='inner', predicate='within')
                  .drop(columns=['geometry', 'index_right']))
print(f'After AOI clip: {len(df):,}  (removed {n3-len(df):,})')
df['photon_id'] = np.arange(len(df))
print(f'\n{df.overpass.nunique()} overpasses, {df.overpass_date.min().date()} to {df.overpass_date.max().date()}')

# Cell 4 — per-date feature extraction (strip reads)
with rasterio.open(os.path.join(FEAT_DIR, f'S2_{DATES[0]}_features.tif')) as src:
    GRID_CRS, GRID_TF, H, W = src.crs, src.transform, src.height, src.width
xs, ys = Transformer.from_crs('EPSG:4326', GRID_CRS, always_xy=True).transform(df.lon.values, df.lat.values)
r, c = rowcol(GRID_TF, xs, ys)
df['pix_row'], df['pix_col'] = np.asarray(r), np.asarray(c)
df = df[(df.pix_row >= 0) & (df.pix_row < H) & (df.pix_col >= 0) & (df.pix_col < W)].copy()
print(f'Inside grid: {len(df):,} photons')

def extract(date):
    fpath = os.path.join(FEAT_DIR, f'S2_{date}_features.tif')
    mpath = os.path.join(MASK_DIR, f'S2_{date}_automask.tif')
    out = []
    with rasterio.open(fpath) as fs, rasterio.open(mpath) as ms:
        assert fs.transform == GRID_TF and (fs.height, fs.width) == (H, W), f'{date}: grid differs from {DATES[0]}'
        for r0 in range(0, H, STRIP_ROWS):
            sel = df[(df.pix_row >= r0) & (df.pix_row < r0 + STRIP_ROWS)]
            if sel.empty: continue
            win = Window(0, r0, W, min(STRIP_ROWS, H - r0))
            f = fs.read(window=win); m = ms.read(1, window=win)
            rr, cc = sel.pix_row.values - r0, sel.pix_col.values
            block = sel[['photon_id']].copy()
            block[FEATURE_NAMES] = f[:, rr, cc].T
            block['is_water'] = m[rr, cc] == 1
            out.append(block)
    t = pd.concat(out, ignore_index=True)
    t = t[t.is_water].dropna(subset=FEATURE_NAMES).drop(columns='is_water')
    t['scene_id'] = date
    return t

per_date = []
for d in DATES:
    t = extract(d)
    print(f'{d}: {len(t):,} photons on water with valid features')
    per_date.append(t)
cand = pd.concat(per_date, ignore_index=True).merge(
    df[['photon_id', 'depth_m', 'confidence', 'lat', 'lon', 'pix_row', 'pix_col',
        'overpass', 'overpass_date', 'rgt', 'cycle'] + [x for x in ('spot', 'gt') if x in df.columns]],
    on='photon_id')
cand['dt_days'] = (cand.overpass_date - pd.to_datetime(cand.scene_id, format='%Y%m%d')).dt.days

# Cell 5 — nearest-in-time pairing
if PAIRING == 'nearest':
    cand['abs_dt'] = cand.dt_days.abs()
    matched = (cand.sort_values(['photon_id', 'abs_dt'])
                   .drop_duplicates('photon_id', keep='first').drop(columns='abs_dt'))
else:
    matched = cand
print(f'Matched photons: {len(matched):,}  ({PAIRING} pairing)')
print(matched.groupby('scene_id').agg(photons=('photon_id', 'size'), overpasses=('overpass', 'nunique'),
                                        median_abs_dt=('dt_days', lambda s: s.abs().median()),
                                        max_abs_dt=('dt_days', lambda s: s.abs().max())))

# Cell 6 — aggregate and save
def mode(s): return s.value_counts().index[0]
df_pix = (matched.groupby(['scene_id', 'pix_row', 'pix_col'])
          .agg(depth_m=('depth_m', 'median'), n_photons=('depth_m', 'size'), depth_std=('depth_m', 'std'),
               lat=('lat', 'mean'), lon=('lon', 'mean'),
               overpass=('overpass', mode), n_overpasses=('overpass', 'nunique'),
               overpass_date=('overpass_date', 'min'), dt_days=('dt_days', 'median'),
               **{f: (f, 'first') for f in FEATURE_NAMES})
          .reset_index())
n = len(df_pix)
df_pix = df_pix[df_pix.depth_std.fillna(0) < MAX_PIX_STD]
print(f'Pixels: {len(df_pix):,}  (dropped {n-len(df_pix):,} with depth_std ≥ {MAX_PIX_STD} m)')

for d, g in df_pix.groupby('scene_id'):
    p = os.path.join(OUT_DIR, f'matched_perpixel_{d}.csv'); g.to_csv(p, index=False)
    print(f'Saved {os.path.basename(p)}: {len(g):,} pixels, depth {g.depth_m.min():.1f}–{g.depth_m.max():.1f} m')
p = os.path.join(OUT_DIR, 'matched_perpixel_all.csv'); df_pix.to_csv(p, index=False)
print(f'Saved {os.path.basename(p)}: {len(df_pix):,} pixels  <- training table for 06')

# Cell 7 — where each date's labels are, Δt and depth distributions
cols = ['#2a6fdb', '#d9480f', '#6b4fbb', '#1b9e77']
fig, axes = plt.subplots(1, 3, figsize=(18, 5.5), constrained_layout=True)
aoi.boundary.plot(ax=axes[0], color='black', lw=1)
for i, (d, g) in enumerate(df_pix.groupby('scene_id')):
    col = cols[i % len(cols)]
    axes[0].scatter(g.lon, g.lat, s=1, color=col, label=f'{d} ({len(g):,} px)')
    axes[1].hist(g.dt_days, bins=40, color=col, alpha=0.7, label=d)
    axes[2].hist(g.depth_m, bins=50, color=col, alpha=0.7, label=d)
axes[0].set_title('Training pixels by image date'); axes[0].set_xlabel('Longitude'); axes[0].set_ylabel('Latitude')
axes[0].legend(markerscale=8)
axes[1].axvline(0, color='black', lw=1)
axes[1].set_title('Overpass − image date (Δt)'); axes[1].set_xlabel('days'); axes[1].set_ylabel('pixels'); axes[1].legend()
axes[2].set_title('ICESat-2 depth per pixel'); axes[2].set_xlabel('depth (m)'); axes[2].set_ylabel('pixels'); axes[2].legend()
p = os.path.join(OUT_DIR, 'matched_qc.png'); fig.savefig(p, dpi=150, bbox_inches='tight'); plt.show(); print('Saved:', p)

# per-overpass summary — one row per overpass, useful for the proposal's per-overpass error reporting
ov = (df_pix.groupby(['scene_id', 'overpass'])
      .agg(date=('overpass_date', 'min'), dt_days=('dt_days', 'median'), pixels=('depth_m', 'size'),
           depth_min=('depth_m', 'min'), depth_max=('depth_m', 'max'))
      .reset_index().sort_values('date'))
ov.to_csv(os.path.join(OUT_DIR, 'overpass_summary.csv'), index=False)
print(ov)

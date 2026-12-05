# Fix 3, step 2 of 3: 06c retrained on the 05b output with 0.2 m minimum depth (slow: Optuna 50 trials). New output folder.
import matplotlib
matplotlib.use('Agg')

# Cell 1 — imports
import os, re, glob, pickle
import numpy as np
import pandas as pd
import rasterio
from rasterio.windows import Window
import matplotlib.pyplot as plt
import matplotlib as mpl
import xgboost as xgb
import optuna
from sklearn.model_selection import GroupShuffleSplit, GroupKFold, train_test_split, cross_val_score
from sklearn.metrics import mean_squared_error, r2_score
optuna.logging.set_verbosity(optuna.logging.WARNING)
print('imports ok')

# Cell 2 — CONFIGURE PATHS HERE
MATCHED_CSV = r"C:\Users\RKURITA\Desktop\Platform_Outputs\Step5_matched_bank_mindepth020\matched_perpixel_all.csv"   # from 05b
FEAT_DIR    = r"C:\Users\RKURITA\Desktop\Platform_Outputs\Step4_model_features_bank"                    # from 04b
MASK_DIR    = r"C:\Users\RKURITA\Desktop\Platform_Outputs\Step3_Acolite_bank"                           # from 03b
OUT_DIR     = r"C:\Users\RKURITA\Desktop\Platform_Outputs\Step6_bathymetry_bank_mindepth020_w20"

GROUP_COL      = 'rgt'        # held out together. 'rgt' = one ground track with ALL its repeat passes.
                              # 'overpass' (= rgt_cycle) leaks: ICESat-2 flies the same track every 91 days, so another
                              # cycle of a held-out track is still in training, over the same ground.
TEST_FRAC      = 0.2          # fraction of overpasses held out for testing
N_TRIALS       = 50           # Optuna trials (as in 06)
CV_FOLDS       = 3            # grouped CV folds inside the training set
COMPARE_RANDOM = True         # also score a random pixel split, to show the inflation
RANDOM_STATE   = 42
STRIP_ROWS     = 512          # raster rows predicted at a time
DEPTH_CLIP     = (0, 30)      # as in 06

FEATURE_NAMES = ['blue','green','red','rededge','nir','ndwi','stumpf',
                 'ln_blue_green','ln_blue_red','ln_green_red','ln_blue_nir']

os.makedirs(OUT_DIR, exist_ok=True)
print('config ok')

# Cell 3 — load + grouped train/test split
df = pd.read_csv(MATCHED_CSV, dtype={'scene_id': str, 'overpass': str})
df['rgt'] = df['overpass'].str.split('_').str[0]          # overpass = '<rgt>_<cycle>'
X, Y, G = df[FEATURE_NAMES].values, df.depth_m.values, df[GROUP_COL].values
# FIX 3: shallow + dark (low-NDWI) pixels, i.e. lagoon-like, are rare (<1%) -> count each one SHALLOW_DARK_WEIGHT times in training
SHALLOW_DARK_WEIGHT, SD_MAX_DEPTH, SD_MAX_NDWI = 20.0, 2.0, 0.8
sd = (df.depth_m.values < SD_MAX_DEPTH) & (df.ndwi.values < SD_MAX_NDWI)
Wt = np.where(sd, SHALLOW_DARK_WEIGHT, 1.0)
print(f'Shallow+dark pixels (depth < {SD_MAX_DEPTH} m, NDWI < {SD_MAX_NDWI}): {sd.sum():,} ({sd.mean():.2%}) weighted x{SHALLOW_DARK_WEIGHT:g} '
      f'-> {Wt[sd].sum()/Wt.sum():.1%} of the training weight')
print(f'{len(df):,} pixels | {df.overpass.nunique()} overpasses on {df.rgt.nunique()} ground tracks | dates: {sorted(df.scene_id.unique())}')

gss = GroupShuffleSplit(n_splits=1, test_size=TEST_FRAC, random_state=RANDOM_STATE)
idx_train, idx_test = next(gss.split(X, Y, G))
test_groups = sorted(set(G[idx_test]))
print(f'Train: {len(idx_train):,} px from {len(set(G[idx_train]))} {GROUP_COL} groups')
print(f'Test : {len(idx_test):,} px from {len(test_groups)} {GROUP_COL} groups -> {test_groups}')
X_train, Y_train, G_train = X[idx_train], Y[idx_train], G[idx_train]
W_train = Wt[idx_train]
X_test, Y_test = X[idx_test], Y[idx_test]

# Cell 4 — Bayesian optimisation
n_folds = min(CV_FOLDS, len(set(G_train)))
cv = list(GroupKFold(n_splits=n_folds).split(X_train, Y_train, G_train))

def objective(trial):
    params = {
        'objective': 'reg:squarederror',
        'n_estimators':     trial.suggest_int('n_estimators', 100, 800),   # was 100-400
        'max_depth':        trial.suggest_int('max_depth', 3, 15),
        'learning_rate':    trial.suggest_float('learning_rate', 0.01, 0.3),
        'subsample':        trial.suggest_float('subsample', 0.5, 1.0),
        'colsample_bytree': trial.suggest_float('colsample_bytree', 0.5, 1.0),
        'gamma':            trial.suggest_float('gamma', 0, 10),   # was 0-5; best value sat at 4.76, near the edge
        'reg_alpha':        trial.suggest_float('reg_alpha', 0, 2),
        'reg_lambda':       trial.suggest_float('reg_lambda', 0, 2),
        'random_state': RANDOM_STATE, 'n_jobs': -1,
    }
    mse = []
    for tr, va in cv:                                   # weighted fit, plain (unweighted) error on the held-out fold
        m = xgb.XGBRegressor(**params).fit(X_train[tr], Y_train[tr], sample_weight=W_train[tr])
        mse.append(np.mean((m.predict(X_train[va]) - Y_train[va])**2))
    return float(np.mean(mse))

print(f'Running Optuna ({N_TRIALS} trials, {n_folds}-fold grouped CV by {GROUP_COL}) ...')
study = optuna.create_study(direction='minimize', sampler=optuna.samplers.TPESampler(seed=RANDOM_STATE))
study.optimize(objective, n_trials=N_TRIALS)
print(f'Best params: {study.best_params}')
print(f'Best grouped-CV RMSE: {np.sqrt(study.best_value):.3f} m')

# Cell 5 — fit, evaluate, save
def scores(obs, pred):
    r = pred - obs
    return dict(N=len(obs), RMSE=np.sqrt(np.mean(r**2)), MAE=np.mean(np.abs(r)), bias=r.mean(),
                R2=r2_score(obs, pred) if len(obs) > 1 else np.nan)

best_model = xgb.XGBRegressor(**study.best_params, random_state=RANDOM_STATE, n_jobs=-1)
best_model.fit(X_train, Y_train, sample_weight=W_train)
Y_pred = best_model.predict(X_test)

test = df.iloc[idx_test].copy(); test['pred'] = Y_pred; test['residual'] = test.pred - test.depth_m
overall = scores(Y_test, Y_pred)
print('Grouped (held-out overpasses):  ' + '  '.join(f'{k}={v:.3f}' if k != 'N' else f'N={v:,}' for k, v in overall.items()))

by_scene = pd.DataFrame({s: scores(g.depth_m.values, g.pred.values) for s, g in test.groupby('scene_id')}).T
by_over  = pd.DataFrame({o: {**scores(g.depth_m.values, g.pred.values), 'scene_id': g.scene_id.iloc[0],
                             'dt_days': g.dt_days.median() if 'dt_days' in g else np.nan}
                         for o, g in test.groupby('overpass')}).T   # still reported per overpass
print('\nPer date (each date over its own area, so not a fair comparison between dates):'); print(by_scene.round(3))
# fair date comparison: only test pixels that EVERY date sees (same place, same ICESat-2 depth)
n_dates = test.scene_id.nunique()
pix = test.pix_row.astype(str) + '_' + test.pix_col.astype(str)
in_all = pix.map(pix.value_counts()) == n_dates
by_scene_overlap = (pd.DataFrame({s: scores(g.depth_m.values, g.pred.values) for s, g in test[in_all].groupby('scene_id')}).T
                    if n_dates > 1 and in_all.any() else pd.DataFrame())
print(f'Per date, overlap only ({in_all.sum() // n_dates:,} test pixels seen by every date):'); print(by_scene_overlap.round(3))
print('Per held-out overpass:'); print(by_over.round(3))

comparison = {'grouped by overpass': overall}
if COMPARE_RANDOM:   # same hyper-parameters, random pixel split of the same size
    # (with PAIRING='all' a pixel seen by both dates can land in train AND test here, so expect more inflation)
    tr, te = train_test_split(np.arange(len(X)), test_size=len(idx_test)/len(X), random_state=RANDOM_STATE)
    m = xgb.XGBRegressor(**study.best_params, random_state=RANDOM_STATE, n_jobs=-1).fit(X[tr], Y[tr])
    comparison['random pixel split'] = scores(Y[te], m.predict(X[te]))
comp = pd.DataFrame(comparison).T
print('Split comparison (inflation from random splitting):'); print(comp.round(3))

with open(os.path.join(OUT_DIR, 'xgb_model.pkl'), 'wb') as f: pickle.dump(best_model, f)
test.to_csv(os.path.join(OUT_DIR, 'test_predictions.csv'), index=False)
by_over.to_csv(os.path.join(OUT_DIR, 'errors_by_overpass.csv'))
by_scene_overlap.to_csv(os.path.join(OUT_DIR, 'errors_by_date_overlap.csv'))
comp.to_csv(os.path.join(OUT_DIR, 'split_comparison.csv'))
print('Saved model, test_predictions.csv, errors_by_overpass.csv, split_comparison.csv')

# Cell 6 — density scatter (06 style) + per-overpass RMSE + feature importance
mpl.rcParams['font.family'] = 'DejaVu Sans'
fig, axes = plt.subplots(1, 3, figsize=(20, 6), gridspec_kw=dict(width_ratios=[1.1, 1, 1]))
ax = axes[0]
hb = ax.hexbin(Y_test, Y_pred, gridsize=70, cmap='viridis', mincnt=1, bins='log')
lims = [min(Y_test.min(), Y_pred.min()), max(Y_test.max(), Y_pred.max())]
ax.plot(lims, lims, 'r--', lw=2, label='1:1')
ax.plot([], [], ' ', label=f"RMSE = {overall['RMSE']:.2f} m"); ax.plot([], [], ' ', label=f"R² = {overall['R2']:.2f}")
ax.plot([], [], ' ', label=f"bias = {overall['bias']:+.2f} m")
plt.colorbar(hb, ax=ax, label='log(N pixels)')
ax.set_xlim(lims); ax.set_ylim(lims); ax.legend(loc='upper left')
ax.set_xlabel('ICESat-2 ATL24 depth (m)', weight='bold'); ax.set_ylabel('Predicted depth (m)', weight='bold')
ax.set_title(f'Held-out {GROUP_COL} groups ({len(test_groups)})', weight='bold')

ax = axes[1]
bo = by_over.sort_values('RMSE')
cols = {s: c for s, c in zip(sorted(df.scene_id.unique()), ['#2a6fdb', '#d9480f', '#6b4fbb', '#1b9e77'])}
ax.barh(bo.index.astype(str), bo.RMSE.astype(float), color=[cols[s] for s in bo.scene_id])
ax.axvline(overall['RMSE'], color='black', ls='--', lw=1)
handles = [mpl.patches.Patch(color=c, label=f'image {s}') for s, c in cols.items()]
handles.append(mpl.lines.Line2D([], [], color='black', ls='--', label='pooled'))
ax.set_xlabel('RMSE (m)'); ax.set_title('Error per held-out overpass', weight='bold'); ax.legend(handles=handles)

ax = axes[2]
imp = best_model.feature_importances_; o = np.argsort(imp)
ax.barh(np.array(FEATURE_NAMES)[o], imp[o], color='#3d5a80')
ax.set_xlabel('Importance (gain)'); ax.set_title('XGBoost feature importance', weight='bold')
plt.tight_layout()
p = os.path.join(OUT_DIR, 'model_evaluation.png'); fig.savefig(p, dpi=300, bbox_inches='tight'); plt.show(); print('Saved:', p)

# Cell 5b — out-of-fold predictions for every track -> oof_predictions.csv (used by notebook 10)
OOF_FOLDS = min(5, df[GROUP_COL].nunique())
params = best_model.get_params()                      # same settings (and GPU/CPU choice) as the final model
oof = np.full(len(df), np.nan, 'float32')
for k, (tr, te) in enumerate(GroupKFold(n_splits=OOF_FOLDS).split(X, Y, G), 1):
    m = xgb.XGBRegressor(**params).fit(X[tr], Y[tr], sample_weight=Wt[tr])
    oof[te] = m.predict(X[te])
    print(f'  fold {k}/{OOF_FOLDS}: held out tracks {sorted(set(G[te]))}  '
          f'RMSE {np.sqrt(np.mean((oof[te] - Y[te])**2)):.3f} m  ({len(te):,} px)')
keep = [c for c in ['scene_id', 'overpass', 'rgt', 'pix_row', 'pix_col', 'lat', 'lon', 'dt_days', 'depth_m'] if c in df.columns]
oof_df = df[keep].copy(); oof_df['pred'] = oof
oof_all = scores(oof_df.depth_m.values, oof_df.pred.values)
print('Out-of-fold, all tracks:  ' + '  '.join(f'{k}={v:.3f}' if k != 'N' else f'N={v:,}' for k, v in oof_all.items()))
by_track = pd.DataFrame({t: scores(g.depth_m.values, g.pred.values) for t, g in oof_df.groupby(GROUP_COL)}).T.sort_values('RMSE')
print('Per track (out-of-fold):'); print(by_track.round(3))
oof_df.to_csv(os.path.join(OUT_DIR, 'oof_predictions.csv'), index=False)
by_track.to_csv(os.path.join(OUT_DIR, 'errors_by_track_oof.csv'))
print('Saved oof_predictions.csv and errors_by_track_oof.csv')

# Cell 7 — S2_<date>_bathymetry.tif for every date
feat_files = sorted(glob.glob(os.path.join(FEAT_DIR, 'S2_*_features.tif')))
DATES = [re.search(r'S2_(\w+?)_features\.tif', os.path.basename(p)).group(1) for p in feat_files]
bathy = {}
for d in DATES:
    fpath = os.path.join(FEAT_DIR, f'S2_{d}_features.tif'); mpath = os.path.join(MASK_DIR, f'S2_{d}_automask.tif')
    opath = os.path.join(OUT_DIR, f'S2_{d}_bathymetry.tif')
    with rasterio.open(fpath) as fs, rasterio.open(mpath) as ms:
        H, W = fs.height, fs.width
        prof = fs.profile.copy(); prof.update(count=1, dtype='float32', nodata=np.nan, compress='lzw', tiled=True, BIGTIFF='IF_SAFER')
        n = 0
        with rasterio.open(opath, 'w', **prof) as dst:
            for r0 in range(0, H, STRIP_ROWS):
                win = Window(0, r0, W, min(STRIP_ROWS, H - r0))
                f = fs.read(window=win).reshape(len(FEATURE_NAMES), -1).T
                water = (ms.read(1, window=win) == 1).ravel()
                ok = water & np.isfinite(f).all(axis=1)
                out = np.full(f.shape[0], np.nan, 'float32')
                if ok.any(): out[ok] = np.clip(best_model.predict(f[ok]), *DEPTH_CLIP)
                dst.write(out.reshape(win.height, W), 1, window=win); n += int(ok.sum())
    bathy[d] = opath
    print(f'{d}: predicted {n:,} water pixels -> {os.path.basename(opath)}')

# Cell 8 — merged map, source map, overlap difference
rank_tbl = by_scene_overlap if len(by_scene_overlap) else by_scene      # same pixels for every date = fair
rank = [s for s in rank_tbl.sort_values('RMSE').index if s in bathy] + [d for d in DATES if d not in rank_tbl.index]
print('Priority (best first):', rank)
srcs = [rasterio.open(bathy[d]) for d in rank]
H, W = srcs[0].height, srcs[0].width
prof = srcs[0].profile.copy()
merged_p, source_p = os.path.join(OUT_DIR, 'bathymetry_merged.tif'), os.path.join(OUT_DIR, 'bathymetry_source_date.tif')
diffs = []
with rasterio.open(merged_p, 'w', **prof) as dm, rasterio.open(source_p, 'w', **{**prof, 'dtype': 'int16', 'nodata': -1}) as ds:
    for r0 in range(0, H, STRIP_ROWS):
        win = Window(0, r0, W, min(STRIP_ROWS, H - r0))
        layers = [s.read(1, window=win) for s in srcs]
        merged = np.full(layers[0].shape, np.nan, 'float32'); source = np.full(layers[0].shape, -1, 'int16')
        for i, a in enumerate(layers):
            take = np.isnan(merged) & np.isfinite(a); merged[take] = a[take]; source[take] = i
        if len(layers) > 1:
            both = np.isfinite(layers[0]) & np.isfinite(layers[1])
            if both.any(): diffs.append((layers[1] - layers[0])[both])
        dm.write(merged, 1, window=win); ds.write(source, 1, window=win)
for s in srcs: s.close()
with open(os.path.join(OUT_DIR, 'bathymetry_source_date_legend.txt'), 'w') as f:
    f.write('\n'.join(f'{i} = {d}' for i, d in enumerate(rank)))
print(f'Saved {os.path.basename(merged_p)} and {os.path.basename(source_p)} (values: ' + ', '.join(f'{i}={d}' for i, d in enumerate(rank)) + ')')
if diffs:
    dd = np.concatenate(diffs)
    print(f'Overlap {rank[1]} − {rank[0]}: {dd.size:,} px, mean {dd.mean():+.2f} m, sd {dd.std():.2f} m, '
          f'{np.mean(np.abs(dd) <= 0.5):.0%} within ±0.5 m')

# Cell 8b — S2_<date>_bathymetry_noswir.tif + bathymetry_merged_noswir.tif (clouds kept, no cloud holes)
NDWI_THRESHOLD = -0.1                # same as 03c / notebook 03
EPS, N_STUMPF = 1e-6, 1000.0         # same as 04b

def features_from_stack(st):         # st: (5, rows, cols) blue, green, red, rededge, nir -> same 11 features as 04b
    blue, green, red, rededge, nir = st
    with np.errstate(divide='ignore', invalid='ignore'):
        ndwi = (green - nir) / np.where(green + nir == 0, np.nan, green + nir)
        stumpf = np.log(N_STUMPF * np.clip(blue, EPS, None)) / np.log(N_STUMPF * np.clip(green, EPS, None))
    lb, lg = np.log(np.clip(blue, EPS, None)), np.log(np.clip(green, EPS, None))
    lr, ln = np.log(np.clip(red, EPS, None)), np.log(np.clip(nir, EPS, None))
    return np.stack([blue, green, red, rededge, nir, ndwi, stumpf, lb - lg, lb - lr, lg - lr, lb - ln]), ndwi

bathy_ns = {}
for d in DATES:
    spath = os.path.join(MASK_DIR, f'S2_{d}_stack.tif')
    opath = os.path.join(OUT_DIR, f'S2_{d}_bathymetry_noswir.tif')
    with rasterio.open(spath) as ss:
        H, W = ss.height, ss.width
        prof = ss.profile.copy(); prof.update(count=1, dtype='float32', nodata=np.nan, compress='lzw', tiled=True, BIGTIFF='IF_SAFER')
        n = 0
        with rasterio.open(opath, 'w', **prof) as dst:
            for r0 in range(0, H, STRIP_ROWS):
                win = Window(0, r0, W, min(STRIP_ROWS, H - r0))
                feats, ndwi = features_from_stack(ss.read(window=win).astype('float32'))
                f = feats.reshape(len(FEATURE_NAMES), -1).T
                ok = (ndwi.ravel() > NDWI_THRESHOLD) & np.isfinite(f).all(axis=1)      # NDWI water only, no SWIR test
                out = np.full(f.shape[0], np.nan, 'float32')
                if ok.any(): out[ok] = np.clip(best_model.predict(f[ok]), *DEPTH_CLIP)
                dst.write(out.reshape(win.height, W), 1, window=win); n += int(ok.sum())
    bathy_ns[d] = opath
    with rasterio.open(bathy[d]) as s:                      # the cloud-masked version from Cell 7, for comparison
        n_masked = sum(int(np.isfinite(s.read(1, window=Window(0, r0, s.width, min(STRIP_ROWS, s.height - r0)))).sum())
                       for r0 in range(0, s.height, STRIP_ROWS))
    print(f'{d}: predicted {n:,} pixels (cloud-masked map had {n_masked:,}; {n - n_masked:+,} filled back) -> {os.path.basename(opath)}')

# merge the dates the same way as Cell 8 (same priority)
srcs = [rasterio.open(bathy_ns[d]) for d in rank]
merged_ns = os.path.join(OUT_DIR, 'bathymetry_merged_noswir.tif')
with rasterio.open(merged_ns, 'w', **srcs[0].profile) as dm:
    for r0 in range(0, srcs[0].height, STRIP_ROWS):
        win = Window(0, r0, srcs[0].width, min(STRIP_ROWS, srcs[0].height - r0))
        merged = np.full((win.height, win.width), np.nan, 'float32')
        for s in srcs:
            a = s.read(1, window=win); take = np.isnan(merged) & np.isfinite(a); merged[take] = a[take]
        dm.write(merged, 1, window=win)
for s in srcs: s.close()
print(f'Saved {os.path.basename(merged_ns)} (clouds kept; NaN only on land / outside the AOI)')

# Cell 9 — quick-look maps (downsampled for display)
def small(path, band=1):
    with rasterio.open(path) as s:
        f = max(1, int(max(s.height, s.width) / 2000))
        return s.read(band, out_shape=(s.height // f, s.width // f), resampling=rasterio.enums.Resampling.nearest)
try:
    import cmocean; cmap = cmocean.cm.deep
except ImportError:
    cmap = 'YlGnBu'
panels = [(bathy[d], f'Image {d}') for d in rank] + [(merged_p, 'Merged')]
fig, axes = plt.subplots(1, len(panels) + 1, figsize=(6*(len(panels) + 1), 6), constrained_layout=True)
for ax, (p, t) in zip(axes, panels):
    im = ax.imshow(small(p), cmap=cmap, vmin=0, vmax=20); ax.set_title(t, weight='bold'); ax.axis('off')
fig.colorbar(im, ax=axes[:len(panels)].tolist(), shrink=0.7, label='Predicted depth (m)')
srcmap = small(source_p).astype(float); srcmap[srcmap < 0] = np.nan
cm = mpl.colors.ListedColormap(['#2a6fdb', '#d9480f', '#6b4fbb', '#1b9e77'][:len(rank)])
axes[-1].imshow(srcmap, cmap=cm, vmin=-0.5, vmax=len(rank) - 0.5, interpolation='nearest')
axes[-1].legend(handles=[plt.Rectangle((0, 0), 1, 1, color=cm(i)) for i in range(len(rank))], labels=rank,
                loc='lower left', title='Source image'); axes[-1].set_title('Which date each pixel uses', weight='bold')
axes[-1].axis('off')
p = os.path.join(OUT_DIR, 'bathymetry_maps.png'); fig.savefig(p, dpi=200, bbox_inches='tight'); plt.show(); print('Saved:', p)





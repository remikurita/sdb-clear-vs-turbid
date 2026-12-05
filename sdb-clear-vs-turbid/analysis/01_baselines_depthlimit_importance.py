# v2 (fixed): Winyah baselines now train on the SAME rows as 06w_v5 (CoNED included).
# Presentation analyses (bathymetry only), both sites, same held-out test sets as the final XGBoost models:
#  1. Baselines on the SAME grouped test set: Stumpf log-ratio linear regression, Random Forest, vs XGBoost (saved predictions)
#  2. Error by 1 m depth bin (out-of-fold, all groups) + effective optical depth limit (RMSE <= 20 % of bin depth AND beats null)
#  3. Winyah H2: error vs turbidity (red reflectance) at matched depths
#  4. H3: permutation importance of the saved XGBoost model at each site (same held-out pixels)
# Run (Miniforge):  conda activate xgboost   then   python pres_analysis.py      (~15-30 min)
import os, pickle, numpy as np, pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from sklearn.linear_model import LinearRegression
from sklearn.ensemble import RandomForestRegressor
from sklearn.inspection import permutation_importance

OUT = r"C:\Users\RKURITA\Desktop\presentation_figs_v2"; os.makedirs(OUT, exist_ok=True)
F = ['blue', 'green', 'red', 'rededge', 'nir', 'ndwi', 'stumpf', 'ln_blue_green', 'ln_blue_red', 'ln_green_red', 'ln_blue_nir']
C6 = r"C:\Users\RKURITA\Desktop\Platform_Outputs\Step6_bathymetry_bank_mindepth020_w20 USE ME"
W6 = r"C:\Users\RKURITA\Desktop\WinyahBay\Winyah_Outputs\Step6_bathymetry_v5"
SITES = {
    'Caicos (clear)': dict(matched=r"C:\Users\RKURITA\Desktop\Platform_Outputs\Step5_matched_bank_mindepth020\matched_perpixel_all.csv",
                           test=os.path.join(C6, 'test_predictions.csv'), oof=os.path.join(C6, 'oof_predictions.csv'),
                           model=os.path.join(C6, 'xgb_model.pkl'), group='rgt'),
    'Winyah Bay (turbid)': dict(matched=r"C:\Users\RKURITA\Desktop\WinyahBay\Winyah_Outputs\Step5_matched_v5\matched_perpixel_all.csv",
                                test=os.path.join(W6, 'test_predictions.csv'), oof=os.path.join(W6, 'oof_predictions.csv'),
                                model=os.path.join(W6, 'xgb_model.pkl'), group='block'),
}
N_TRAIN_MAX, SEED = 600_000, 42
rng = np.random.default_rng(SEED)

def scores(o, p):
    r = p - o; ss = ((o - o.mean()) ** 2).sum()
    return dict(N=len(o), RMSE=np.sqrt(np.mean(r ** 2)), MAE=np.mean(np.abs(r)), bias=r.mean(), R2=1 - (r ** 2).sum() / ss)

base_rows, bins_all, imp_all = [], {}, {}
for site, c in SITES.items():
    print(f'\n===== {site} =====')
    test = pd.read_csv(c['test'], dtype={'scene_id': str, 'overpass': str, 'block': str, 'rgt': str})
    cols = F + ['depth_m', 'overpass', 'scene_id'] + (['block', 'role', 'source'] if c['group'] == 'block' else [])
    m = pd.read_csv(c['matched'], usecols=lambda x: x in cols, dtype={'scene_id': str, 'overpass': str, 'block': str})
    if c['group'] == 'rgt':
        m['rgt'] = m.overpass.str.split('_').str[0]; test['rgt'] = test.overpass.str.split('_').str[0]
    else:
        # v2: rebuild EXACTLY the 06w_v5 training rows (roles train+validate, so CoNED trains too; 100k rows per source; same block split)
        from sklearn.model_selection import GroupShuffleSplit
        m = m[m.role.isin(['train', 'validate'])]
        m = pd.concat([g.sample(min(len(g), 100000), random_state=42) for _, g in m.groupby('source')]).reset_index(drop=True)
        itr, ite = next(GroupShuffleSplit(n_splits=1, test_size=0.2, random_state=42).split(m[F].values, m.depth_m.values, m['block'].values))
        assert len(ite) == len(test), f'split mismatch: {len(ite)} vs {len(test)} test rows'
        m = m.iloc[itr]
    train = m[~m[c['group']].isin(set(test[c['group']]))].dropna(subset=F + ['depth_m'])
    if len(train) > N_TRAIN_MAX: train = train.sample(N_TRAIN_MAX, random_state=SEED)
    test = test.dropna(subset=F + ['depth_m', 'pred'])
    print(f'baseline training rows {len(train):,} (held-out groups excluded) | test rows {len(test):,}')
    y = test.depth_m.values
    lin = LinearRegression().fit(train[['stumpf']], train.depth_m)          # classic Stumpf et al. (2003) log-ratio model
    rf = RandomForestRegressor(n_estimators=150, min_samples_leaf=5, max_features=0.5, n_jobs=-1, random_state=SEED).fit(train[F], train.depth_m)
    preds = {'Null (training mean)': np.full(len(y), train.depth_m.mean()), 'Stumpf log-ratio (linear)': lin.predict(test[['stumpf']]),
             'Random Forest': rf.predict(test[F]), 'XGBoost (final model)': test.pred.values}
    for k, p in preds.items():
        s = scores(y, p); s.update(site=site, model=k); base_rows.append(s)
        print(f'  {k:28s} RMSE {s["RMSE"]:.2f} m  MAE {s["MAE"]:.2f}  bias {s["bias"]:+.2f}  R2 {s["R2"]:.2f}')
    # ---- depth bins, out-of-fold ----
    oof = pd.read_csv(c['oof']).dropna(subset=['depth_m', 'pred'])
    oof['bin'] = np.floor(oof.depth_m).clip(0, 25).astype(int)
    tm = train.depth_m.mean()
    b = oof.groupby('bin').apply(lambda g: pd.Series(dict(N=len(g), mean_depth=g.depth_m.mean(), RMSE=np.sqrt(np.mean((g.pred - g.depth_m) ** 2)),
                                                          bias=(g.pred - g.depth_m).mean(), null_RMSE=np.sqrt(np.mean((tm - g.depth_m) ** 2)))))
    b = b[b.N >= 50]; b['RMSE_pct'] = 100 * b.RMSE / b.mean_depth.clip(lower=0.5); b['beats_null'] = b.RMSE < b.null_RMSE
    ok = (b.RMSE_pct <= 20) & b.beats_null
    limit = np.nan
    for k in sorted(b.index):                                             # deepest bin of the first run of OK bins starting at >= 2 m
        if k < 2: continue
        if ok[k]: limit = k + 1
        elif not np.isnan(limit): break
    print(f'  Effective optical depth limit (RMSE <= 20% of depth and beats null, from 2 m): {limit} m')
    print(b.round(2).to_string())
    bins_all[site] = (b, limit)
    # ---- H3 permutation importance on the same held-out pixels ----
    model = pickle.load(open(c['model'], 'rb'))
    sm = test.sample(min(20000, len(test)), random_state=SEED)
    pi = permutation_importance(model, sm[F], sm.depth_m, scoring='neg_root_mean_squared_error', n_repeats=5, random_state=SEED, n_jobs=-1)
    imp_all[site] = pd.Series(pi.importances_mean, index=F).sort_values(ascending=False)
    print('  Permutation importance (RMSE increase, m):', imp_all[site].round(3).to_dict())
    # ---- H2 Winyah: error vs turbidity at matched depth ----
    if c['group'] == 'block':
        mm = pd.read_csv(c['matched'], usecols=['scene_id', 'pix_row', 'pix_col', 'source', 'red', 'nir'], dtype={'scene_id': str})
        o2 = pd.read_csv(c['oof'], dtype={'scene_id': str}).merge(mm, on=['scene_id', 'pix_row', 'pix_col', 'source'], how='inner').dropna(subset=['red', 'pred'])
        o2['abs_err'] = (o2.pred - o2.depth_m).abs()
        o2['depth_bin'] = pd.cut(o2.depth_m, [0, 1, 2, 4, 6, 10, 20], right=False)
        o2['turbidity'] = pd.qcut(o2.red, 3, labels=['low', 'medium', 'high'])
        h2 = o2.groupby(['depth_bin', 'turbidity']).abs_err.agg(['median', 'size']).unstack()
        print('\n  H2 Winyah: median |error| (m) by depth bin x turbidity tercile (red reflectance):'); print(h2.round(2).to_string())
        h2.round(3).to_csv(os.path.join(OUT, 'winyah_H2_error_vs_turbidity.csv'))
        thr = o2.red.quantile([1 / 3, 2 / 3]).values
        print(f'  turbidity terciles of red reflectance: low < {thr[0]:.4f} <= medium < {thr[1]:.4f} <= high')
        fig, ax = plt.subplots(figsize=(8, 5))
        med = h2['median']
        for t, col in zip(['low', 'medium', 'high'], ['#4c9be8', '#e8a33d', '#a0522d']):
            ax.plot(range(len(med)), med[t].values, 'o-', color=col, lw=2, label=f'{t} turbidity')
        ax.set_xticks(range(len(med))); ax.set_xticklabels([f'{int(i.left)}–{int(i.right)} m' for i in med.index])
        ax.set_xlabel('True depth'); ax.set_ylabel('Median |error| (m)'); ax.grid(alpha=.3); ax.legend()
        ax.set_title('Winyah Bay: error vs turbidity at matched depth (out-of-fold)', weight='bold')
        fig.savefig(os.path.join(OUT, 'fig_winyah_H2_turbidity.png'), dpi=200, bbox_inches='tight'); plt.close(fig)

# ---------------- figures + tables ----------------
bt = pd.DataFrame(base_rows)[['site', 'model', 'N', 'RMSE', 'MAE', 'bias', 'R2']]
bt.round(3).to_csv(os.path.join(OUT, 'baselines_both_sites.csv'), index=False)
fig, axes = plt.subplots(1, 2, figsize=(13, 4.8), sharey=True)
cols = ['#bdbdbd', '#8da0cb', '#66c2a5', '#fc8d62']
for ax, site in zip(axes, SITES):
    t = bt[bt.site == site]
    ax.barh(t.model, t.RMSE, color=cols)
    for i, (r, r2) in enumerate(zip(t.RMSE, t.R2)): ax.text(r + 0.03, i, f'{r:.2f} m  (R² {r2:.2f})', va='center')
    ax.set_title(site, weight='bold'); ax.set_xlabel('Held-out RMSE (m)'); ax.invert_yaxis(); ax.set_xlim(0, t.RMSE.max() * 1.45)
fig.suptitle('Same grouped test set: baselines vs XGBoost', weight='bold'); fig.tight_layout()
fig.savefig(os.path.join(OUT, 'fig_baselines.png'), dpi=200, bbox_inches='tight'); plt.close(fig)

fig, ax = plt.subplots(figsize=(9, 5))
for (site, (b, lim)), col in zip(bins_all.items(), ['#1f77b4', '#a0522d']):
    ax.plot(b.index + 0.5, b.RMSE, 'o-', color=col, lw=2, label=f'{site}  (limit ≈ {lim if np.isfinite(lim) else "none"} m)')
    b.to_csv(os.path.join(OUT, f'depth_bins_{site.split()[0].lower()}.csv'))
dd = np.linspace(0.5, 25, 50); ax.plot(dd, 0.2 * dd, 'k--', lw=1, label='20 % of depth')
ax.set_xlabel('True depth (m, 1 m bins)'); ax.set_ylabel('RMSE (m), out-of-fold'); ax.grid(alpha=.3); ax.legend()
ax.set_title('Error with depth and effective optical depth limit', weight='bold')
fig.savefig(os.path.join(OUT, 'fig_depth_bins.png'), dpi=200, bbox_inches='tight'); plt.close(fig)

fig, axes = plt.subplots(1, 2, figsize=(13, 4.8))
for ax, (site, s) in zip(axes, imp_all.items()):
    s = s.iloc[::-1]
    ax.barh(s.index, s.values, color=['#a0522d' if n in ('red', 'nir', 'rededge', 'ln_blue_nir') else '#1f77b4' for n in s.index])
    ax.set_title(site, weight='bold'); ax.set_xlabel('RMSE increase when shuffled (m)')
fig.suptitle('Which features does the model rely on? (brown = red/NIR, blue = blue-green)', weight='bold'); fig.tight_layout()
fig.savefig(os.path.join(OUT, 'fig_feature_importance.png'), dpi=200, bbox_inches='tight'); plt.close(fig)
print(f'\nAll figures and tables saved to {OUT}')

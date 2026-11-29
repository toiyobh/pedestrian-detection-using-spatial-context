"""Robustness check of the B vs. spatial comparison (pedestrian level, incl. 1/2/3 s before the event).

For each run the test window scores are normalised within (split, seed) in one of three ways:
  thr  : score - val threshold      (what report.py uses)
  z    : z-score within the test split
  rank : percentile rank within the test split
Pedestrian score = mean over its windows, then averaged over the 3 seeds (seed ensemble).
Delta AUC (model - B) with a paired, class-stratified bootstrap over pedestrians (2000 resamples):
mean, 95% CI and P(delta <= 0).

Usage: python analysis.py --ds jaad pie
"""
import argparse
import glob
import os

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

import config as C

MODELS = ['B', 'BS', 'BS_road', 'BS_depth']


def load(ds):
    protocol = 'cv' if ds == 'jaad' else 'official'
    rows = []
    for f in glob.glob(os.path.join(C.RES_DIR, 'preds', f'{ds}_{protocol}', '*.parquet')):
        key, seed = os.path.basename(f)[:-8].rsplit('_', 1)
        split, rest = key.split('_', 1)
        setting = 'before_dp' if rest.startswith('before_dp') else 'all'
        p = pd.read_parquet(f)
        p['split'], p['setting'], p['feats'], p['seed'] = split, setting, rest[len(setting) + 1:], int(seed)
        rows.append(p)
    return pd.concat(rows, ignore_index=True)


def normalise(p, how):
    g = p.groupby(['split', 'seed', 'setting', 'feats']).score
    if how == 'thr':
        return p.score - p.thr
    if how == 'z':
        return (p.score - g.transform('mean')) / (g.transform('std') + 1e-9)
    return g.rank(pct=True)


def ped_scores(p, horizon=None):
    if horizon is not None:
        p = p[(p.event >= 0) & (p.frame == (p.event - horizon * C.FPS) // C.STEP * C.STEP)]
    s = p.groupby(['feats', 'seed', 'pid']).agg(y=('y', 'first'), s=('ns', 'mean')).reset_index()
    return s.groupby(['feats', 'pid']).agg(y=('y', 'first'), s=('s', 'mean')).reset_index()  # seed ensemble


def boot_delta(a, b, y, n=2000, seed=0):
    rng = np.random.default_rng(seed)
    i0, i1 = np.where(y == 0)[0], np.where(y == 1)[0]
    base = roc_auc_score(y, a) - roc_auc_score(y, b)
    d = np.empty(n)
    for k in range(n):
        idx = np.concatenate([rng.choice(i0, len(i0)), rng.choice(i1, len(i1))])
        d[k] = roc_auc_score(y[idx], a[idx]) - roc_auc_score(y[idx], b[idx])
    return base, np.percentile(d, 2.5), np.percentile(d, 97.5), float((d <= 0).mean())


def run(ds):
    P = load(ds)
    out = []
    for setting in ['all', 'before_dp']:
        for how in ['thr', 'z', 'rank']:
            p = P[P.setting == setting].copy()
            p['ns'] = normalise(p, how)
            for hz in [None, 1, 2, 3]:
                s = ped_scores(p, hz)
                wide = s.pivot(index='pid', columns='feats', values='s').dropna()
                y = s.drop_duplicates('pid').set_index('pid').y.loc[wide.index].values
                if len(np.unique(y)) < 2 or (y == 0).sum() < 3:
                    continue
                r = dict(ds=ds, setting=setting, norm=how, horizon='all windows' if hz is None else f'{hz}s',
                         n_stay=int((y == 0).sum()), n_cross=int((y == 1).sum()),
                         auc_B=roc_auc_score(y, wide['B']))
                for m in MODELS[1:]:
                    if m not in wide:
                        continue
                    d, lo, hi, p0 = boot_delta(wide[m].values, wide['B'].values, y)
                    r[f'auc_{m}'] = roc_auc_score(y, wide[m])
                    r[f'd_{m}'] = f'{d:+.3f} [{lo:+.3f}, {hi:+.3f}] p={p0:.3f}'
                out.append(r)
    return pd.DataFrame(out)


if __name__ == '__main__':
    ap = argparse.ArgumentParser(); ap.add_argument('--ds', nargs='+', default=['jaad', 'pie'])
    a = ap.parse_args()
    df = pd.concat([run(d) for d in a.ds], ignore_index=True)
    df.to_csv(os.path.join(C.RES_DIR, 'robustness.csv'), index=False)
    pd.set_option('display.width', 250); pd.set_option('display.max_columns', 30)
    for (ds, st), g in df.groupby(['ds', 'setting'], sort=False):
        print(f'\n=== {ds} / {st}')
        print(g.drop(columns=['ds', 'setting']).round(3).to_string(index=False))
